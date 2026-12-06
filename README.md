# Knowledge Distillation on CIFAR-10 (PyTorch)

Compressing a large ResNet-18 **teacher** into a tiny CNN **student** using Knowledge Distillation (KD). The project trains both models on CIFAR-10, sweeps the distillation hyperparameters (temperature `T` and weight `α`), and compares the models on accuracy, parameter count, model size, and inference time.

## Overview

| Step | Description |
|------|-------------|
| 1 | Train a **Teacher**: ResNet-18 (CIFAR variant, 3×3 stem, no max-pool) |
| 2 | Train a **Student baseline**: small 6-conv CNN with cross-entropy only |
| 3 | Train the **Student with KD** using KL divergence + cross-entropy |
| 4 | Sweep `T ∈ {1, 2, 4, 8}` × `α ∈ {0.1, 0.5, 0.9}` (12 runs) |
| 5 | Compare accuracy, #params, model size (MB), and inference time |

## Distillation loss

```
L = α · T² · KL( softmax(z_s / T) ‖ softmax(z_t / T) ) + (1 − α) · CE(z_s, y)
```

- `z_s`, `z_t`: student and teacher logits
- **T (temperature):** softens the teacher's output distribution so the student can learn class similarities ("dark knowledge")
- **α:** weight of the distillation term; `1 − α` weights the hard-label cross-entropy
- The `T²` factor keeps gradient magnitudes comparable across temperatures

## Architectures

- **Teacher:** ResNet-18 adapted for 32×32 inputs, 11,173,962 parameters
- **Student:** 3 stages of two `Conv-BN-ReLU` layers (32 → 64 → 128 channels), max-pooling between stages, global average pooling, and a linear classifier, 288,746 parameters

## Results

Setup: Teacher 20 epochs, Student 15 epochs (SGD + Nesterov, OneCycleLR, mixed precision), single seed (42), CUDA GPU.

### Model comparison

| Model | Test Acc (%) | Parameters | Size (MB) | Inference (ms / 256 imgs) |
|-------|:-----------:|-----------:|:---------:|:-------------------------:|
| Teacher (ResNet-18) | **93.14** | 11,173,962 | 42.70 | 97.12 |
| Student baseline (no KD) | 87.55 | 288,746 | 1.12 | 8.04 |
| Student + KD (T=8, α=0.5) | 89.46 | 288,746 | 1.12 | 8.10 |

- The student is **38.7× smaller** in parameters and about **12× faster** at inference than the teacher.
- KD improves the student by **+1.91 points** over the baseline, narrowing the gap to the teacher from 5.59 to 3.68 points, at no extra inference cost.

### Temperature / alpha sweep (student test accuracy, %)

| | α = 0.1 | α = 0.5 | α = 0.9 |
|---|:---:|:---:|:---:|
| **T = 1** | 87.52 | 87.45 | 87.20 |
| **T = 2** | 87.75 | 88.21 | 89.00 |
| **T = 4** | 88.24 | 89.28 | 89.35 |
| **T = 8** | 88.04 | **89.46** | 89.06 |

Baseline (no KD): **87.55%**

### Observations

- **T = 1 gives no benefit** (≈ baseline, slightly worse at high α): the teacher's outputs are too sharp to carry extra information.
- **Higher temperatures help:** T = 4 and T = 8 give the best results, with the best configuration at **T = 8, α = 0.5**.
- **Larger α helps at low/moderate T:** at T = 2 the accuracy rises steadily from α = 0.1 to α = 0.9, so trusting the teacher more pays off once its outputs are softened.
- **Balance matters at high T:** at T = 8, α = 0.5 beats α = 0.9, suggesting the hard labels still add useful signal.
- Differences of a few tenths of a point are within typical seed-to-seed noise; these are single-seed runs, so repeat with multiple seeds before drawing firm conclusions.

## Getting started

### Requirements

- Python 3.9+
- `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `jupyter`
- A GPU is strongly recommended (CPU training will be very slow)

```bash
pip install torch torchvision numpy pandas matplotlib jupyter
```

### Run

**Google Colab (easiest):** upload `Knowledge_Distillation_CIFAR10.ipynb`, choose *Runtime → Change runtime type → GPU*, then *Runtime → Run all*.

**Locally:**

```bash
jupyter notebook Knowledge_Distillation_CIFAR10.ipynb
```

CIFAR-10 is downloaded automatically to `./data` on the first run.

### Configuration

Edit the config cell at the top of the notebook:

| Variable | Default | Meaning |
|----------|---------|---------|
| `FAST_MODE` | `False` | `True` runs a tiny 3-epoch smoke test |
| `TEACHER_EPOCHS` | 20 | Teacher training epochs |
| `STUDENT_EPOCHS` | 15 | Student training epochs (baseline and KD) |
| `BATCH_SIZE` | 128 | Training batch size |
| `TEMPERATURES` | `[1, 2, 4, 8]` | Temperatures to sweep |
| `ALPHAS` | `[0.1, 0.5, 0.9]` | Alpha values to sweep |
| `SEED` | 42 | Random seed |

Approximate runtime on a Colab T4 with the defaults: about 8 min for the teacher, 5 min for the baseline, and 5 min per KD run (roughly 70 min for the full 12-run sweep).

## Outputs

- `teacher.pth`: trained teacher weights
- Plots: sweep heatmap, accuracy vs. temperature, learning curves (baseline vs. best KD), and bar charts of accuracy / parameters / size
- Comparison table (accuracy, parameters, size, inference time)

## Project structure

```
.
├── Knowledge_Distillation_CIFAR10.ipynb   # full experiment
├── README.md
├── data/                                  # CIFAR-10 (auto-downloaded)
└── teacher.pth                            # saved teacher weights (after running)
```

## Possible extensions

- Repeat each configuration with multiple seeds and report mean ± std
- Train longer or use a stronger teacher
- Try feature-based distillation (intermediate-layer matching) or attention transfer
- Combine KD with quantization or pruning for further compression
- Distil from an ensemble of teachers

## References

- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- He et al. *Deep Residual Learning for Image Recognition.* 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Krizhevsky. *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10). 2009.
