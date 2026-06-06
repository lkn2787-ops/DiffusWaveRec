# DiffusionWaveRec — Weakly-Supervised PMT Waveform Simulation & Reconstruction

[![arXiv](https://img.shields.io/badge/arXiv-2602.05767v1-b31b1b)](https://arxiv.org/abs/2602.05767v1)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11%2B-orange)](https://www.tensorflow.org/)

**DiffusionWaveRec** implements a **bidirectional conditional diffusion network**
for weakly-supervised photomultiplier tube (PMT) waveform simulation and
reconstruction.  The method requires no per-sample ground-truth PE labels —
only raw waveforms and a rough initial PE estimate — and iteratively refines
both waveform generation and PE counting through alternating diffusion models.

> 📄 **Published on** arXiv — [2602.05767v1](https://arxiv.org/abs/2602.05767v1)

---

## Key Innovation

| Challenge | DiffusionWaveRec Solution |
|-----------|--------------------------|
| No ground-truth PE labels in real experiments | Conditional diffusion with iterative self-refinement |
| Overlapping photons in ns-scale windows are hard to resolve | Bidirectional DFA (PE→waveform) ↔ DFB (waveform→PE) |
| Initial rough labels are noisy and incomplete | Each iteration replaces labels with improved DFB predictions |

### Iterative Refinement Loop

```
Rough PE Labels ──→ [DFA: PE→Waveform] ──→ Synthetic Waveforms
                                                │
                                                ▼
Improved Labels ←── [DFB: Waveform→PE] ←────────┘
      │
      └──→ feed back to DFA for next round (DFA2 → DFB2 → ...)
```

### Key Results

| Metric | Value |
|--------|-------|
| Normalised PE-count resolution (1–5 PE) | **99%** of fully-supervised |
| Timing resolution | **80%** of fully-supervised |
| Training requirement | No ground-truth PE labels needed |

---

## Quick Start

### Installation

```bash
git clone https://github.com/your-username/diffwave.git
cd diffwave
pip install -r requirements.txt
pip install -e .
```

### 5-Minute Demo

```python
from diffwave import GaussianDiffusion, DiffusionModel, build_unet
from diffwave.data import load_waveform_dataset, create_dataset

# Load data
waveforms, labels = load_waveform_dataset("data/waveforms.txt", "data/labels.txt")
train_ds, val_ds = create_dataset(waveforms, labels, batch_size=256)

# Build DFA model (PE → waveform)
network = build_unet(waveform_length=1000, waveform_channels=1)
ema = build_unet(waveform_length=1000, waveform_channels=1)
ema.set_weights(network.get_weights())

gdf = GaussianDiffusion(timesteps=200)
model = DiffusionModel(network, ema, timesteps=200, gdf_util=gdf)
model.compile(optimizer="adam")

model.fit(train_ds, validation_data=val_ds, epochs=50)

# Generate new waveforms
labels_cond = labels[:10].reshape(10, 1000, 1)
generated = model.generate_images(10, labels_cond, waveform_length=1000)
```

See [`examples/quickstart.py`](examples/quickstart.py) for a complete
end-to-end iterative pipeline demo.

---

## Project Structure

```
diffwave/
├── README.md                    # This file
├── README-CH.md                 # Chinese documentation
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installer
├── LICENSE                      # MIT License
│
├── diffwave/                    # Python package
│   ├── __init__.py              # Public API
│   ├── unet.py                  # UNet architecture
│   ├── diffusion.py             # GaussianDiffusion + DiffusionModel
│   ├── data.py                  # Data loading & tf.data pipelines
│   ├── labels.py                # Label generation utilities
│   ├── preprocessing.py         # Waveform filtering & initial labelling
│   └── evaluation.py            # Photon sequence evaluation metrics
│
├── scripts/                     # CLI entry points
│   ├── train.py                 # Train DFA or DFB model
│   ├── generate.py              # Generate waveforms (single-label mode)
│   ├── batch_generate.py        # Batch generation for next-round data
│   └── preprocess_data.py       # Full preprocessing pipeline
│
└── examples/
    └── quickstart.py            # End-to-end iterative training demo
```

---

## Methodology

### Conditional Diffusion Models

The framework uses **two conditional diffusion models** that operate in
opposite directions:

**DiffusionA (DFA)** — PE sequence → waveform generation:
- Input: Gaussian noise, conditioned on PE hit-time labels
- Output: Realistic PMT waveforms matching the given PE distribution
- Learns the mapping from photon arrival times to waveform shapes

**DiffusionB (DFB)** — Waveform → PE sequence reconstruction:
- Input: Gaussian noise, conditioned on waveform data
- Output: PE hit-time sequences (photon counting)
- Learns to deconvolve overlapping SPE pulses

Both share the same **1D UNet architecture** with time-conditioned
residual blocks, self-attention at deep levels, and a conditioning
input for the cross-modal signal.  The only difference between DFA
and DFB is which modality serves as the target vs. condition.

### Iterative Self-Improvement

1. **Round 1**: Rough PE labels (from bilateral filtering) → **DFA1** → synthetic waveforms → **DFB1** → improved labels
2. **Round 2**: DFB1 labels → **DFA2** → better waveforms → **DFB2** → even better labels
3. **Round N**: Repeat until the PE-count resolution converges

Each round uses the previous round's output as its input, progressively
refining both generation quality and reconstruction accuracy.

---

## Usage

### 1. Preprocess Raw Data

```bash
python scripts/preprocess_data.py \
    --input_file raw_waveforms.txt \
    --method bilateral \
    --output_dir ./processed/
```

### 2. Train DFA1 (PE → Waveform)

```bash
python scripts/train.py \
    --mode DFA \
    --waveform_file ./processed/filtered_waveforms.txt \
    --label_file ./processed/initial_labels.txt \
    --exp_name DFA1 \
    --epochs 50 --batch_size 256
```

### 3. Generate Synthetic Waveforms

```bash
python scripts/generate.py \
    --weight_file DFA1/checkpoints/epoch_50.weights.h5 \
    --label_type file \
    --label_file labels.txt \
    --num_samples 600000 \
    --output_dir ./generated_waveforms/
```

### 4. Train DFB1 (Waveform → PE)

```bash
python scripts/train.py \
    --mode DFB \
    --waveform_file ./generated_waveforms/diffusion_output.txt \
    --label_file labels.txt \
    --exp_name DFB1 \
    --epochs 50 --batch_size 256
```

### 5. Iterate (DFA2, DFB2, ...)

Replace initial labels with DFB1 predictions and repeat steps 2–4.

---

## API Reference

### Models

| Function | Description |
|----------|-------------|
| `build_unet(waveform_length, waveform_channels, widths, ...)` | Build 1D conditional UNet |
| `GaussianDiffusion(beta_start, beta_end, timesteps)` | DDPM diffusion schedule |
| `DiffusionModel(network, ema_network, timesteps, gdf_util)` | Training + inference wrapper |

### Data

| Function | Description |
|----------|-------------|
| `load_waveform_dataset(waveform_path, label_path)` | Load waveforms + labels from txt |
| `create_dataset(waveforms, labels, batch_size, val_split)` | Build tf.data pipeline |
| `LossHistoryCallback(save_dir)` | Log loss + plot curves |

### Labels

| Function | Description |
|----------|-------------|
| `extract_time_distribution(waveforms, threshold)` | Single-PE hit-time distribution |
| `generate_labels_from_distribution(time_dist, num_labels, ...)` | Synthetic label dataset |
| `create_labels(label_type, num_samples, ...)` | Simple labels for inference |

### Preprocessing

| Function | Description |
|----------|-------------|
| `apply_bilateral_filter(waveforms)` | Bilateral filter denoising |
| `compute_noise_threshold(waveforms)` | Baseline noise + threshold estimation |
| `make_labels(waveforms, threshold)` | Peak-finding label extraction |

### Evaluation

| Function | Description |
|----------|-------------|
| `compute_classification_metrics(truth, pred)` | Precision, recall, F1, IoU |
| `plot_photon_count_confusion(truth, pred, save_path)` | PE-count confusion matrix |
| `plot_first_hit_comparison(truth, pred, save_dir)` | Timing resolution by PE class |

---

## Dependencies

- Python ≥ 3.8
- TensorFlow ≥ 2.11
- NumPy, SciPy, scikit-learn
- Matplotlib, Seaborn (visualization)
- OpenCV (`opencv-python`, optional — for bilateral filtering)
- h5py

```bash
pip install -r requirements.txt
```

---

## Research Background

PMTs are widely used in particle physics experiments (e.g. **JUNO**).
The accuracy of PMT waveform reconstruction directly affects detector
resolution.  When multiple photons arrive within nanosecond windows,
resolving individual photoelectrons is challenging.

Supervised deep learning achieves excellent performance but requires
ground-truth PE labels that are unavailable in real experimental data.
DiffusionWaveRec bridges this gap: it achieves **99% of supervised
PE-count resolution** and **80% of supervised timing resolution**
using only raw waveforms and a rough initial estimate — no per-sample
labels required.

---

## Citation

```bibtex
@article{DiffusionWaveRec2026,
  title     = {PMT Waveform Simulation and Reconstruction with
               Conditional Diffusion Network},
  journal   = {arXiv preprint},
  eprint    = {2602.05767v1},
  year      = {2026}
}
```

**Related resources:**
- DDPM: Ho et al., *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020
- [JUNO Experiment](https://www.juno.ihep.ac.cn/)

---

## License

This project is licensed under the [MIT License](LICENSE).
