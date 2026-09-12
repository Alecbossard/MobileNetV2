# MobileNetV2 Fine-Tuning on CIFAR-100

Two-stage transfer-learning pipeline for **CIFAR-100 image classification** using an ImageNet-pretrained **MobileNetV2** backbone.

The project focuses on efficient fine-tuning of a lightweight convolutional neural network through staged training, data augmentation, regularization and an optimized TensorFlow input pipeline.

## Highlights

- ImageNet-pretrained MobileNetV2 backbone
- Two-stage transfer-learning strategy
- Selective fine-tuning of upper backbone layers
- Strong data augmentation
- Label smoothing
- Cosine-decay learning-rate scheduling
- Mixed-precision training on compatible GPUs
- Efficient `tf.data` pipeline with prefetching
- Evaluation on both a 1,000-image proxy set and the full CIFAR-100 test set
- **Reported test accuracy: >71%**

---

## Training Strategy

The model is trained in two stages.

### Stage 1 — Classification Head Training

The MobileNetV2 backbone is frozen and a new classification head is trained on CIFAR-100.

```text
Input Image
    ↓
MobileNetV2 Backbone
    ↓
Global Average Pooling
    ↓
Dropout
    ↓
Dense Layer (100 classes)
```

Only the newly added classification layers are updated during this stage.

This allows the new head to adapt to CIFAR-100 without immediately modifying the pretrained ImageNet representation.

### Stage 2 — Fine-Tuning

After the classification head has stabilized, upper layers of the MobileNetV2 backbone are selectively unfrozen.

Fine-tuning is then performed with a lower learning rate to adapt higher-level visual features to CIFAR-100 while limiting destructive changes to the pretrained representation.

The unfreezing point can be controlled through the `FINE_TUNE_AT` configuration.

---

## Regularization & Data Augmentation

The training pipeline includes several techniques to improve generalization.

### Data Augmentation

Training images are augmented with transformations such as:

- horizontal flipping,
- rotation,
- translation,
- zoom.

### Label Smoothing

Label smoothing is applied to reduce over-confidence and improve generalization.

### Learning-Rate Scheduling

A **cosine-decay** schedule is used to progressively reduce the learning rate during training.

---

## Performance Optimizations

### Mixed Precision

TensorFlow mixed precision (`mixed_float16`) is enabled on compatible hardware.

This can reduce memory usage and improve training throughput on supported GPUs.

### Efficient Input Pipeline

The dataset pipeline uses TensorFlow `tf.data` with:

- parallel mapping,
- batching,
- `AUTOTUNE`,
- prefetching.

This helps keep the training pipeline efficient and minimizes data-loading bottlenecks.

---

## Evaluation

The model is evaluated on two test configurations:

### Proxy Test Set

A fixed subset of **1,000 CIFAR-100 test images** can be used for fast evaluation during experimentation.

### Full Test Set

The final model is also evaluated on the complete **10,000-image CIFAR-100 test set**.

The project reports a final test accuracy of **more than 71%**.

---

## Tech Stack

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- `tf.data`
- Mixed Precision
- Transfer Learning
- Fine-Tuning

---

## Project Structure

```text
MobileNetV2/
├── data_loader.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

### `data_loader.py`

Responsible for:

- loading CIFAR-100,
- preparing train/test datasets,
- preprocessing input images.

### `train.py`

Contains the complete training pipeline:

- MobileNetV2 model creation,
- classification-head definition,
- augmentation,
- Stage 1 training,
- Stage 2 fine-tuning,
- learning-rate scheduling,
- evaluation.

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Clone the Repository

```bash
git clone https://github.com/Alecbossard/MobileNetV2.git
cd MobileNetV2
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Training

```bash
python train.py
```

On the first run, CIFAR-100 is downloaded automatically through TensorFlow/Keras.

---

## Main Configuration

The main hyperparameters can be adjusted in the training script.

Typical settings include:

| Parameter | Purpose |
|---|---|
| `IMG_SIZE` | Input image resolution |
| `BATCH` | Batch size |
| `EPOCHS_STAGE1` | Number of frozen-backbone training epochs |
| `EPOCHS_STAGE2` | Number of fine-tuning epochs |
| `FINE_TUNE_AT` | Layer index from which MobileNetV2 is unfrozen |

The current pipeline uses a two-stage setup with a frozen backbone first, followed by low-learning-rate fine-tuning.

---

## Why MobileNetV2?

MobileNetV2 is a lightweight CNN architecture designed to provide a strong trade-off between:

- model size,
- computational cost,
- inference efficiency,
- classification performance.

This makes it a useful architecture for experimenting with transfer learning and resource-conscious computer vision systems.

---

## Possible Extensions

Potential improvements include:

- TensorBoard or Weights & Biases experiment tracking,
- confusion-matrix analysis,
- per-class accuracy evaluation,
- Grad-CAM visualizations,
- model export to TensorFlow Lite,
- quantization,
- benchmarking on embedded or edge hardware.

---

## Author

**Alec Bossard**  
Engineering student in Robotics and Interactive Systems at UPSSITECH – University of Toulouse.

[LinkedIn](https://www.linkedin.com/in/alec-bossard/)
