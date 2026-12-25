# 🌴 Palm Tree Detection Application

![Demo: the model detecting and counting palm trees in drone photos](assets/palm_tree_demo.gif)

<!--
![Palm trees detected in an aerial image](assets/palm_tree_fig.png)
-->
Counting trees by hand on a large plantation is slow and error-prone. **Palm Tree Detection Application** automates it: give it an aerial (drone) photo of a farm and it finds every palm tree, draws a bounding box around it, and returns the total count.

Under the hood it fine-tunes a Faster R-CNN detector (`fasterrcnn_resnet50_fpn` from torchvision) and wraps the whole workflow in a reproducible MLOps setup: a DVC pipeline for training, MLflow for experiment tracking, and a FastAPI service packaged with Docker for serving.

---

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Training the model](#training-the-model)
- [Evaluation](#evaluation)
- [Serving predictions](#serving-predictions)
- [Configuration reference](#configuration-reference)
- [Roadmap](#roadmap)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)

---

## Highlights

| | |
|---|---|
| **Model** | Faster R-CNN with a ResNet-50 FPN backbone, pre-trained on COCO and fine-tuned for palm trees |
| **Output** | Palm tree count, bounding boxes and confidence scores per image |
| **Pipeline** | Four DVC stages: ingest data → prepare base model → train → evaluate |
| **Tracking** | Parameters, losses and metrics logged to MLflow (hosted on DagsHub) |
| **Hardware** | Runs on Apple Silicon Macs (MPS) locally and NVIDIA GPUs (CUDA) in the cloud, falling back to CPU |
| **Serving** | REST API built with FastAPI, containerised with a CUDA-ready Docker image for cloud deployment |

---

## How it works

```
 Kaggle dataset ──► Data ingestion ──► Base model setup ──► Training ──► Evaluation
                    (download +        (load pre-trained    (fine-tune    (mAP / MAE
                     unzip)             Faster R-CNN,        with SGD,     on test set,
                                        new class head)      log MLflow)   log MLflow)
                                                                  │
                                                                  ▼
                                                         model.pth ──► FastAPI /predict
```

### Data

The model learns from the [Aerial Images of Palm Trees](https://www.kaggle.com/datasets/riotulab/aerial-images-of-palm-trees/data) dataset on Kaggle: drone photographs of a palm plantation, each annotated with bounding boxes. Annotations come as CSV files (`train_labels.csv`, `test_labels.csv`), one row per box:

| Column | Meaning |
|---|---|
| `filename` | Image the box belongs to |
| `width`, `height` | Image dimensions |
| `class` | `Palm` or `Tree` |
| `xmin`, `ymin` | Top-left corner of the box |
| `xmax`, `ymax` | Bottom-right corner of the box |

Images are resized to 512 × 512 for training and the box coordinates are scaled to match.

### Model

The detector starts from torchvision's COCO-pretrained `fasterrcnn_resnet50_fpn`. Its classification head is replaced with a new one for 3 classes (background, palm, other tree), and the network is then fine-tuned on the palm dataset. Only detections labelled as **palm** are counted.

---

## Project structure

```
Palm-tree-detection-Application/
├── config/config.yaml          # Paths, dataset ID, MLflow URI
├── params.yaml                 # Training hyperparameters
├── dvc.yaml                    # Pipeline definition
├── train.py                    # Run every stage in one go (without DVC)
├── server.py                   # FastAPI inference service
├── Dockerfile                  # CUDA serving image for cloud GPUs
├── research/                   # Exploration and Colab notebooks
└── src/palmTreesCounter/
    ├── core/                   # Data ingestion, base model, trainer, evaluation
    ├── pipeline/               # One entry point per pipeline stage
    ├── configurations/         # Reads YAML into typed config objects
    ├── definitions/            # Config dataclasses and the PyTorch Dataset
    └── utils/                  # Helpers and metrics
```

---

## Getting started

### Requirements

- **macOS** on Apple Silicon (M1/M2/M3/M4) for local work, or a **cloud machine with an NVIDIA GPU**
- **Python 3.10–3.12** (PyTorch 2.4 does not support newer versions)
- A **Kaggle account** for downloading the dataset
- Optional: Docker for serving

### Hardware: MPS on Mac, CUDA in the cloud

The code picks the fastest device automatically (see `get_device()` in `src/palmTreesCounter/utils/common.py`):

| Where you run it | Device used |
|---|---|
| Cloud VM / Colab with an NVIDIA GPU | `cuda` |
| Mac with Apple Silicon | `mps` (Metal Performance Shaders) |
| Anything else | `cpu` |

The log prints `Using device: ...` at the start of each stage so you can confirm which one is active.

### 1. Clone and install

```bash
git clone https://github.com/Agbeli/Palm-tree-detection-Application.git
cd Palm-tree-detection-Application

# macOS: install Python 3.12 with Homebrew if you don't have it
brew install python@3.12

python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt  # also installs this package in editable mode
```

### 2. Add your Kaggle credentials

1. On [kaggle.com](https://www.kaggle.com), open **Settings → API → Create New Token**. This downloads `kaggle.json`.
2. Move it into place:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

On a cloud machine, upload `kaggle.json` to the same `~/.kaggle/` location.

### 3. (Optional) Connect MLflow tracking

Runs are logged to the MLflow server set in `config/config.yaml`. To send them to DagsHub, set your credentials before training:

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/Agbeli/Palm-tree-detection-Application.mlflow
export MLFLOW_TRACKING_USERNAME=<your-dagshub-username>
export MLFLOW_TRACKING_PASSWORD=<your-dagshub-token>
```

---

## Training the model

**With DVC (recommended).** DVC only re-runs stages whose code, config or parameters changed:

```bash
dvc repro
```

**Without DVC.** Runs all four stages in order:

```bash
python train.py
```

Outputs are written to `artifacts/`:

| Path | Contents |
|---|---|
| `artifacts/data_ingestion/` | Downloaded and unzipped dataset |
| `artifacts/base_model/base_model.pth` | Pre-trained model with the new class head |
| `artifacts/training/model.pth` | Fine-tuned model |

**On a Mac (MPS).** Training runs on the Apple GPU automatically. A few torchvision detection ops are not implemented for MPS yet, so the project sets `PYTORCH_ENABLE_MPS_FALLBACK=1` for you (in `src/palmTreesCounter/__init__.py` and `server.py`), letting those ops run on the CPU instead of stopping training.

**In the cloud (CUDA).** On any machine with an NVIDIA GPU and CUDA drivers (AWS, GCP, Azure, Lambda, etc.), the same commands use the GPU with no changes. For a free option, open [`research/PalmTreesCounter_google_colab.ipynb`](research/PalmTreesCounter_google_colab.ipynb) in Google Colab and choose **Runtime → Change runtime type → GPU**.

---

## Evaluation

The model is judged on how well it **finds** each palm tree and on how close its **count** is to the true number:

- **mAP (mean Average Precision):** the standard object-detection score. A predicted box counts as correct when it overlaps a true box enough (IoU). Reported as `map` (averaged over IoU 0.50–0.95, COCO style), `map_50` (IoU ≥ 0.50) and `map_75` (IoU ≥ 0.75). Higher is better, from 0 to 1.
- **MAE (Mean Absolute Error):** on average, how many trees the count is off by. Lower is better.

All metrics are logged to MLflow after each validation and evaluation run.

| Metric | Score |
|---|---|
| mAP@[.5:.95] | 0.31 |
| mAP@.5 | 0.60 |
| mAP@.75 | 0.30 |
| Count MAE | 21.6 |

Scores are on the 70 test images after 3 epochs at 512 × 512 (batch size 8), trained on an Apple M5 GPU (MPS). The count MAE includes every detection the model returns, even low-confidence ones, which inflates it.

---

## Serving predictions

The API loads the trained model from `model/model.pth`.

### Run locally

```bash
mkdir -p model
cp artifacts/training/model.pth model/model.pth
uvicorn server:app --port 10000
```

On a Mac the API serves on MPS; on a cloud GPU it uses CUDA.

### Run with Docker (cloud GPU)

```bash
docker build -t palm-tree-detection-app .
docker run -d --gpus all -p 10000:10000 palm-tree-detection-app
```

The image is based on `nvidia/cuda` and is meant for cloud machines with NVIDIA GPUs (it needs the NVIDIA Container Toolkit for `--gpus all`). Docker on macOS cannot access the Apple GPU, so on a Mac run the API locally as shown above to get MPS acceleration.

### Endpoints

| Method | Route | Description |
|---|---|---|
| `POST` | `/predict` | Upload an image; returns the palm count, boxes and scores |
| `GET` | `/health` | Liveness check |
| `GET` | `/docs` | Interactive Swagger documentation |

**Example**

```bash
curl -X POST http://localhost:10000/predict \
     -F "file=@my_farm.jpg"
```

```json
{
  "palm_tree_count": 42,
  "boxes": [[12.3, 40.1, 58.7, 90.2], ...],
  "scores": [0.97, ...]
}
```

Each box is `[xmin, ymin, xmax, ymax]`.

---

## Configuration reference

**`params.yaml`**: hyperparameters

| Key | Default | Description |
|---|---|---|
| `IMAGE_SIZE` | 512 | Training image size (pixels) |
| `BATCH_SIZE` | 8 | Images per batch |
| `EPOCHS` | 3 | Training epochs |
| `LEARNING_RATE` | 0.01 | SGD learning rate |
| `NUM_CLASSES` | 3 | Background + palm + other tree |
| `WEIGHTS` | DEFAULT | torchvision pre-trained weights |

**`config/config.yaml`**: paths, the Kaggle `dataset_identifier`, and `mlflow_uri`.

---

## Roadmap

- [ ] Train for more epochs and tune hyperparameters
- [ ] Return an annotated image from the API
- [ ] Add CI with GitHub Actions

---

## Authors

**Agbeli**, [GitHub](https://github.com/Agbeli) · agbeliemmanuel@gmail.com

## License

Released under the [MIT License](LICENSE).
