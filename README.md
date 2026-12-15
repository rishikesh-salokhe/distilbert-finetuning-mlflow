# Fine-Tuning Strategy Comparison (DistilBERT + MLflow)

Does it pay to fine-tune every weight of a language model? This project trains the same model, **DistilBERT**, three different ways on the same task and tracks every run in **MLflow**, so the trade-off between accuracy, training time and the number of trained parameters can be compared side by side.

- **Task:** sentiment classification (positive / negative) on SST-2, the movie-review sentences from the GLUE benchmark.
- **Strategies:** a frozen backbone (train only the new classification head), LoRA (rank 16 adapters), and a full fine-tune (train everything).
- **Tracking:** parameters, per-epoch loss, macro F1 and accuracy, training time, a confusion matrix and a classification report are logged for every run.
- **Dashboard:** a small FastAPI + Next.js app reads the runs from MLflow and shows them in a table. It runs locally and is not hosted.

> This is a local, reproducible experiment, not a live demo. Training is not exposed on the internet.

## Results

3 epochs, 2,000 training sentences, 500 evaluation sentences (the first 500 of the SST-2 validation split), batch size 16, max length 64, seed 42, trained on CPU.

| Strategy | Learning rate | Trainable parameters | Val accuracy | Val macro F1 | Training time |
|---|---|---|---|---|---|
| Frozen backbone | 1e-3 | 592,130 (0.9%) | 83.2% | 0.832 | about 4 min |
| **LoRA (r=16)** | 3e-4 | 887,042 (1.3%) | **86.8%** | **0.868** | about 8 min |
| Full fine-tune | 2e-5 | 66,955,010 (100%) | 85.0% | 0.849 | about 13 min |

![Confusion matrices](docs/images/confusion_matrices.png)

**What the runs show**

- LoRA scored best while training about 1.3% as many parameters as the full fine-tune, in roughly 60% of the time.
- The full fine-tune started to **overfit**: its training loss fell to 0.13, but its validation accuracy peaked at epoch 2 (86.0%) and then dropped to 85.0%.
- The frozen backbone was the cheapest and the weakest, since only the head could adapt.

**Read these numbers with care**

- The evaluation set is only 500 sentences, which is about 1.5 points of noise either way, and each strategy was run with one seed. LoRA is ahead, but the gap to the full fine-tune is **not statistically established**.
- The model is trained on a 2,000-sentence subset to keep CPU runs short, so absolute scores are lower than published SST-2 results.
- Training times are from one CPU machine and will differ on other hardware.
- Learning rates were set per strategy (higher when fewer weights train) and not tuned further.

## Project structure

```
backend/
  train.py          # training for the three strategies, logs to MLflow
  metrics.py        # F1 / accuracy, confusion matrix, text report
  main.py           # FastAPI: GET /health, GET /runs, POST /train
  requirements.txt, .env.example
frontend/app/page.tsx   # dashboard (Next.js)
docs/images/            # confusion matrices and MLflow screenshots
```

## Run it

```bash
cd backend
pip install -r requirements.txt
python train.py --strategy frozen --epochs 3
python train.py --strategy lora   --epochs 3
python train.py --strategy full   --epochs 3
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

Dashboard (optional):

```bash
cd backend && uvicorn main:app --port 8000
cd frontend && npm install && npm run dev            # http://localhost:3000
```

The first run downloads DistilBERT and the SST-2 files from Hugging Face.

## Configuration

Backend (`backend/.env`, all optional): `TRAIN_SAMPLES`, `EVAL_SAMPLES`, `MAX_LENGTH`, `BATCH_SIZE`, `EPOCHS`, `MLFLOW_TRACKING_URI`, `ALLOWED_ORIGINS`, and `ACCESS_CODE` (if set, `POST /train` needs an `X-Access-Code` header). Frontend: `NEXT_PUBLIC_API_URL`.

## Known limits

- Small training and evaluation subsets, one seed per strategy, CPU only.
- One training run at a time; `/train` starts a background job in the API process, which is fine locally but should not be exposed publicly.
- Only the metrics and confusion matrix are saved; trained models are not stored unless `LOG_MODEL=true`.
