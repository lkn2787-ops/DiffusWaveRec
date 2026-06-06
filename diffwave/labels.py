"""Label generation for diffusion model conditioning.

Provides tools for:

- Extracting single-peak hit-time distributions from real waveforms.
- Generating large-scale label datasets with configurable photon-count
  distributions (Poisson, uniform, single-photon).
- Creating simple conditioning labels (all-zeros, single-peak) for
  quick inference tests.
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy import stats


# ---------------------------------------------------------------------------
# Time distribution extraction
# ---------------------------------------------------------------------------

def extract_time_distribution(
    waveforms: np.ndarray,
    threshold: float,
    waveform_length: int = 1000,
    method: str = "histogram",
    smoothing: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract hit-time probability distribution from single-peak waveforms.

    Only waveforms with *exactly one* detected peak are used to build
    the distribution, ensuring pure single-photoelectron timing.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)`` (preferably filtered).
    threshold:
        Minimum peak height for ``find_peaks``.
    waveform_length:
        Number of time bins (typically 1000).
    method:
        Distribution estimation method — ``"histogram"`` or ``"kde"``.
    smoothing:
        Additive smoothing for the histogram (Lidstone-style).  Prevents
        zero-probability bins that would crash ``np.random.choice``.

    Returns
    -------
    tuple
        ``(peak_times, single_peak_indices, prob_dist)`` where:
        - ``peak_times`` — 1D array of peak positions
        - ``single_peak_indices`` — indices of single-peak waveforms
        - ``prob_dist`` — normalised probability distribution (length ``waveform_length``)
    """
    peak_times = []
    single_peak_indices = []

    for i, wf in enumerate(waveforms):
        peaks, _ = find_peaks(wf, height=threshold)
        if len(peaks) == 1:
            peak_times.append(peaks[0])
            single_peak_indices.append(i)

    peak_times = np.array(peak_times)
    single_peak_indices = np.array(single_peak_indices)

    print(f"Total waveforms: {len(waveforms)}")
    print(
        f"Single-peak waveforms: {len(peak_times)} "
        f"({len(peak_times) / len(waveforms):.2%})"
    )

    if method == "histogram":
        hist, _ = np.histogram(
            peak_times, bins=waveform_length, range=(0, waveform_length)
        )
        if smoothing > 0:
            hist = hist + smoothing
        prob_dist = hist / np.sum(hist)
    elif method == "kde":
        if len(peak_times) > 1:
            kde = stats.gaussian_kde(peak_times)
            prob_dist = kde(np.arange(waveform_length))
            prob_dist = prob_dist / np.sum(prob_dist)
        else:
            prob_dist = np.ones(waveform_length) / waveform_length
            print("Warning: Not enough data for KDE, using uniform distribution.")
    else:
        raise ValueError(f"Unknown method: {method!r}")

    print(f"Most probable time bin: {np.argmax(prob_dist)}")
    return peak_times, single_peak_indices, prob_dist


# ---------------------------------------------------------------------------
# Label dataset generation
# ---------------------------------------------------------------------------

def generate_labels_from_distribution(
    time_dist: np.ndarray,
    num_labels: int,
    sequence_length: int = 1000,
    photon_dist_mode: str = "poisson",
    poisson_mean: float = 0.1,
    uniform_pe: int = 10,
    zero_keep_ratio: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic PE label dataset from a hit-time distribution.

    Parameters
    ----------
    time_dist:
        Normalised probability distribution over time bins (length ``sequence_length``).
    num_labels:
        Number of label sequences to generate.
    sequence_length:
        Number of time bins per sequence.
    photon_dist_mode:
        How to determine the number of photons per sequence:
        - ``"poisson"`` — Poisson with mean ``poisson_mean``.
        - ``"single"`` — Always exactly 1 photon.
        - ``"uniform"`` — Uniformly distributed in [1, ``uniform_pe``].
    poisson_mean:
        Poisson mean (only used in ``"poisson"`` mode).
    uniform_pe:
        Upper bound for uniform mode (produces 1..uniform_pe).
    zero_keep_ratio:
        If set (only for Poisson mode), controls the retention ratio of
        zero-photon sequences (useful for adjusting class balance).

    Returns
    -------
    tuple
        ``(labels, photon_counts)`` where ``labels`` has shape
        ``(num_labels, sequence_length)`` and contains integer hit counts.
    """
    if photon_dist_mode == "poisson":
        if zero_keep_ratio is not None:
            poisson_zero_prob = np.exp(-poisson_mean)
            keep_prob = (1.0 - poisson_zero_prob) + poisson_zero_prob * zero_keep_ratio
            estimated_total = int(num_labels / keep_prob * 1.2)
            raw_photons = np.random.poisson(poisson_mean, estimated_total)
            zero_idx = np.where(raw_photons == 0)[0]
            nonzero_idx = np.where(raw_photons > 0)[0]
            target_zero = int(
                num_labels * zero_keep_ratio * poisson_zero_prob / keep_prob
            )
            if len(zero_idx) > target_zero:
                selected_zero = np.random.choice(zero_idx, target_zero, replace=False)
            else:
                selected_zero = zero_idx
            selected = np.concatenate([selected_zero, nonzero_idx])
            if len(selected) > num_labels:
                selected = np.random.choice(selected, num_labels, replace=False)
            photon_counts = raw_photons[selected]
        else:
            photon_counts = np.random.poisson(poisson_mean, num_labels)
    elif photon_dist_mode == "single":
        photon_counts = np.ones(num_labels, dtype=int)
    elif photon_dist_mode == "uniform":
        photon_counts = np.random.randint(1, uniform_pe + 1, size=num_labels)
    else:
        raise ValueError(f"Unknown photon_dist_mode: {photon_dist_mode!r}")

    # Generate hit positions
    labels = np.zeros((num_labels, sequence_length), dtype=np.int32)
    time_indices = np.arange(sequence_length)
    for i, n_ph in enumerate(photon_counts):
        if n_ph > 0:
            hits = np.random.choice(
                time_indices, size=n_ph, p=time_dist, replace=True
            )
            unique, counts = np.unique(hits, return_counts=True)
            labels[i, unique] = counts

    print(f"Generated {num_labels} labels, total photons: {np.sum(labels)}")
    print(f"Zero-photon ratio: {np.mean(photon_counts == 0):.2%}")
    return labels, photon_counts


# ---------------------------------------------------------------------------
# Simple label creators (for inference)
# ---------------------------------------------------------------------------

def create_labels(
    label_type: str,
    num_samples: int,
    waveform_length: int = 1000,
    peak_positions: Optional[List[int]] = None,
) -> np.ndarray:
    """Create simple conditioning labels for inference.

    Parameters
    ----------
    label_type:
        - ``"zeros"`` — all-zero labels (generate pure noise).
        - ``"single_peak"`` — one peak per sample at a random position
          from ``peak_positions`` (or the waveform centre by default).
    num_samples:
        Number of label arrays to create.
    waveform_length:
        Number of time bins.
    peak_positions:
        Candidate peak positions for ``"single_peak"`` mode.

    Returns
    -------
    np.ndarray
        Labels of shape ``(num_samples, waveform_length, 1)``.
    """
    labels = np.zeros((num_samples, waveform_length, 1), dtype=np.float32)

    if label_type == "zeros":
        pass
    elif label_type == "single_peak":
        if peak_positions is None:
            peak_positions = [waveform_length // 2]
        if isinstance(peak_positions, int):
            peak_positions = [peak_positions]
        for i in range(num_samples):
            pos = np.random.choice(peak_positions)
            labels[i, pos, 0] = 1.0
    else:
        raise ValueError(f"Unknown label_type: {label_type!r}")
    return labels


def save_labels(
    labels: np.ndarray,
    photon_counts: np.ndarray,
    output_base: str,
    save_txt: bool = True,
    save_npy: bool = True,
) -> None:
    """Save label arrays and photon-count statistics to disk.

    Parameters
    ----------
    labels:
        2D integer array of shape ``(n, sequence_length)``.
    photon_counts:
        1D integer array of per-sample PE counts.
    output_base:
        Base file path (without extension).
    save_txt, save_npy:
        Which formats to write.
    """
    if save_txt:
        np.savetxt(f"{output_base}.txt", labels, fmt="%d")
        print(f"Saved labels to {output_base}.txt")
    if save_npy:
        np.save(f"{output_base}.npy", labels)
        print(f"Saved labels to {output_base}.npy")
    np.save(f"{output_base}_photon_counts.npy", photon_counts)
    print(f"Saved photon counts to {output_base}_photon_counts.npy")
