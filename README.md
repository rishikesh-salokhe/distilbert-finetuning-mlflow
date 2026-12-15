# Fine-Tuning Strategy Comparison (DistilBERT + MLflow)

Does it pay to fine-tune every weight of a language model? This project trains the same model, **DistilBERT**, three different ways on the same task and tracks every run in **MLflow**, so the trade-off between accuracy, training time and the number of trained parameters can be compared side by side.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rishikesh-salokhe/distilbert-finetuning-mlflow/blob/main/notebooks/distilbert-finetuning-mlflow.ipynb)

- **Task:** sentiment classification (positive / negative) on SST-2, the movie-review sentences from the GLUE benchmark.
- **Strategies:** a frozen backbone (train only the new classification head), LoRA (rank 16 adapters), and a full fine-tune (train everything).
- **Tracking:** parameters, per-epoch loss, macro F1 and accuracy, training time, a confusion matrix and a classification report are logged for every run.
- **Dashboard:** a small FastAPI + Next.js app reads the runs from MLflow and shows them in a table. It runs locally and is not hosted.

> The main write-up is the notebook `notebooks/distilbert-finetuning-mlflow.ipynb` (results, curves and charts are saved in it). This is a reproducible experiment, not a live demo, and training is not exposed on the internet.

## Results

Same setup for every run: 3 epochs, 2,000 training sentences, 500 evaluation sentences (the first 500 of the SST-2 validation split), batch size 16, max length 64, seed 42.

**Main run: Google Colab T4 GPU** (see the notebook for the full output and charts)

| Strategy | Learning rate | Trainable parameters | Val accuracy | Val macro F1 | Final train loss |
|---|---|---|---|---|---|
| Frozen backbone | 1e-3 | 592,130 (0.9%) | 84.2% | 0.841 | 0.383 |
| **LoRA (r=16)** | 3e-4 | 887,042 (1.3%) | **87.2%** | **0.872** | 0.255 |
| Full fine-tune | 2e-5 | 66,955,010 (100%) | 83.2% | 0.831 | 0.129 |

Each T4 run took under a minute (about 0.2, 0.4 and 0.6 minutes).

**Earlier independent run: local CPU** (same code and settings, different hardware)

| Strategy | Val accuracy | Val macro F1 | Training time |
|---|---|---|---|
| Frozen backbone | 83.2% | 0.832 | about 4 min |
| **LoRA (r=16)** | **86.8%** | **0.868** | about 8 min |
| Full fine-tune | 85.0% | 0.849 | about 13 min |

![Confusion matrices](docs/images/confusion_matrices.png)

**What the runs show**

- **LoRA scored best in both setups** (87.2% and 86.8%) while training only about 1.3% as many parameters as the full fine-tune.
- **Full fine-tuning overfits on this small dataset.** On the GPU run its validation F1 was highest after epoch 1 (about 0.84) and fell each epoch while training loss dropped to 0.129; on the earlier CPU run its accuracy peaked at epoch 2 and then fell. Stopping early or using a lower learning rate would likely help it.
- **The frozen backbone was still improving** at epoch 3 (F1 about 0.81, 0.83, 0.84), so it was probably under-trained, not at its limit.
- **Frozen versus full flips between runs** (frozen was ahead on the GPU, behind on the CPU). So a gap of one to two points between those two is within the noise and shouldn't be read as a real ranking.

**Read these numbers with care**

- The evaluation set is only 500 sentences, which is about 1.5 points of noise either way, and each strategy was run once per setup. Only LoRA's lead held up across both setups.
- The model trains on a 2,000-sentence subset to keep runs short, so absolute scores are below published SST-2 results.
- GPU training is not bit-for-bit repeatable, and the two setups differ in hardware and library versions.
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

**Easiest:** click the Colab badge above, set the runtime to T4 GPU and run the notebook.

**Locally:**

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

- Small training and evaluation subsets and one seed per strategy per setup.
- One training run at a time; `/train` starts a background job in the API process, which is fine locally but should not be exposed publicly.
- Only the metrics and confusion matrix are saved; trained models are not stored unless `LOG_MODEL=true`.
