"""DiffusionWaveRec — Weakly-supervised PMT waveform simulation & reconstruction.

Implements a bidirectional conditional diffusion network that performs
both waveform generation (PE sequence → waveform) and waveform
reconstruction (waveform → PE sequence) in an iterative refinement loop
— without requiring per-sample ground-truth PE labels.

Published in arXiv:2602.05767v1.
"""

__version__ = "1.0.0"

from .unet import build_unet
from .diffusion import GaussianDiffusion, DiffusionModel, parse_list_arg
from .data import (
    load_waveform_dataset,
    preprocess_waveform,
    create_dataset,
    LossHistoryCallback,
)
from .labels import (
    extract_time_distribution,
    generate_labels_from_distribution,
    create_labels,
    save_labels,
)
from .preprocessing import (
    apply_bilateral_filter,
    compute_noise_threshold,
    make_labels,
    estimate_initial_labels,
    save_waveforms_txt,
)
from .evaluation import (
    compute_photon_counts,
    compute_classification_metrics,
    plot_photon_count_confusion,
    plot_first_hit_comparison,
    round_to_int,
)
