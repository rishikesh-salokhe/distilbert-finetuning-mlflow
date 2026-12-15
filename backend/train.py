import argparse
import math
import os
import time

from dotenv import load_dotenv

load_dotenv()  # before reading any env var below

import mlflow
import torch
import pandas as pd
from datasets import Dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from metrics import compute_metrics, save_confusion_matrix, text_report

MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased")
TRAIN_SAMPLES = int(os.getenv("TRAIN_SAMPLES", "2000"))
EVAL_SAMPLES = int(os.getenv("EVAL_SAMPLES", "500"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "64"))
EPOCHS = int(os.getenv("EPOCHS", "3"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
ACCUMULATION_STEPS = int(os.getenv("ACCUMULATION_STEPS", "1"))
LOG_MODEL = os.getenv("LOG_MODEL", "false").lower() == "true"

CLASS_NAMES = ["negative", "positive"]
EXPERIMENT = "text-classification"
STRATEGY_NAMES = {
    "frozen": "Frozen Backbone",
    "lora": "LoRA (r=16)",
    "full": "Full Fine-tune",
}
# Only the head trains when frozen, so it can take a bigger step size.
LEARNING_RATES = {"frozen": 1e-3, "lora": 3e-4, "full": 2e-5}


def load_split(name):
    """Read a SST-2 split straight from its parquet file (skips the datasets builder)."""
    path = hf_hub_download(
        "nyu-mll/glue", f"sst2/{name}-00000-of-00001.parquet", repo_type="dataset"
    )
    return Dataset.from_pandas(pd.read_parquet(path), preserve_index=False)


def get_data(tokenizer):
    train = load_split("train").shuffle(seed=42).select(range(TRAIN_SAMPLES))
    val_full = load_split("validation")
    val = val_full.select(range(min(EVAL_SAMPLES, len(val_full))))

    def tokenize(batch):
        return tokenizer(
            batch["sentence"], truncation=True, padding="max_length", max_length=MAX_LENGTH
        )

    cols = ["input_ids", "attention_mask", "label"]
    train = train.map(tokenize, batched=True)
    val = val.map(tokenize, batched=True)
    train.set_format("torch", columns=cols)
    val.set_format("torch", columns=cols)
    return (
        DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(val, batch_size=BATCH_SIZE),
    )


def build_model(strategy):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    if strategy == "frozen":
        for param in model.distilbert.parameters():  # freeze the whole backbone
            param.requires_grad = False
        # the new classification head stays trainable
    elif strategy == "lora":
        config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_lin", "v_lin"],  # attention query and value layers
        )
        model = get_peft_model(model, config)
    # "full": every parameter is trainable by default
    return model


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def train_one_epoch(model, loader, optimizer, scheduler, device, epoch):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["label"],
        )
        loss = outputs.loss / ACCUMULATION_STEPS  # scale for gradient accumulation
        loss.backward()  # compute gradients (accumulates until zero_grad)
        total_loss += outputs.loss.item()

        if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(loader):
            optimizer.step()  # update weights
            scheduler.step()  # update learning rate
            optimizer.zero_grad()  # clear gradients

        if (i + 1) % 20 == 0:
            print(
                f"  epoch {epoch + 1} step {i + 1}/{len(loader)} loss {outputs.loss.item():.4f}",
                flush=True,
            )
    return total_loss / len(loader)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        preds += outputs.logits.argmax(dim=-1).cpu().tolist()
        labels += batch["label"].cpu().tolist()
    return labels, preds


def run_training(strategy, epochs=EPOCHS):
    torch.manual_seed(42)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Strategy: {STRATEGY_NAMES[strategy]} | device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader, val_loader = get_data(tokenizer)
    model = build_model(strategy).to(device)
    trainable, total = count_params(model)
    print(f"Trainable parameters: {trainable:,} of {total:,}", flush=True)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATES[strategy]
    )
    total_steps = math.ceil(len(train_loader) / ACCUMULATION_STEPS) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    with mlflow.start_run(run_name=STRATEGY_NAMES[strategy]):
        mlflow.set_tag("strategy", STRATEGY_NAMES[strategy])
        mlflow.log_params(
            {
                "model": MODEL_NAME,
                "strategy": STRATEGY_NAMES[strategy],
                "learning_rate": LEARNING_RATES[strategy],
                "batch_size": BATCH_SIZE,
                "accumulation_steps": ACCUMULATION_STEPS,
                "epochs": epochs,
                "max_length": MAX_LENGTH,
                "train_samples": TRAIN_SAMPLES,
                "eval_samples": EVAL_SAMPLES,
                "trainable_params": trainable,
                "total_params": total,
                "device": device,
            }
        )

        start = time.time()
        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)
            y_true, y_pred = evaluate_model(model, val_loader, device)
            metrics = compute_metrics(y_true, y_pred)
            mlflow.log_metrics({"train_loss": train_loss, **metrics}, step=epoch)
            print(
                f"Epoch {epoch + 1}/{epochs} | train_loss {train_loss:.4f} | "
                f"val_f1 {metrics['val_f1']:.4f} | val_acc {metrics['val_accuracy']:.4f}",
                flush=True,
            )

        minutes = (time.time() - start) / 60
        mlflow.log_metric("training_time_min", round(minutes, 2))

        cm_path = save_confusion_matrix(
            y_true, y_pred, CLASS_NAMES, f"confusion_matrix_{strategy}.png"
        )
        mlflow.log_artifact(cm_path)
        mlflow.log_text(text_report(y_true, y_pred, CLASS_NAMES), "classification_report.txt")
        if LOG_MODEL:  # large files, so off by default
            mlflow.pytorch.log_model(model, "model")

    print(f"Done in {minutes:.1f} min", flush=True)
    return {"strategy": strategy, **metrics, "train_loss": train_loss, "minutes": minutes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=list(STRATEGY_NAMES), required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    run_training(args.strategy, args.epochs)