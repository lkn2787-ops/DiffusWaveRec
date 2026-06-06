"""Photon sequence evaluation metrics and comparison tools.

Provides functions for comparing predicted PE sequences against
ground-truth labels: photon-count accuracy, confusion matrices,
timing resolution, and visualisation helpers.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    jaccard_score,
)


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------

def round_to_int(arr: np.ndarray) -> np.ndarray:
    """Round array values to the nearest integer."""
    return np.round(arr).astype(int)


def compute_photon_counts(arr: np.ndarray) -> np.ndarray:
    """Sum each row to get per-sample total photon count."""
    return np.sum(arr, axis=1)


def extract_first_hit_times(
    arr: np.ndarray, pe_class: int
) -> np.ndarray:
    """Extract first hit times for samples with a given PE count.

    Parameters
    ----------
    arr:
        Label array of shape ``(n_samples, n_timepoints)``.
    pe_class:
        Target total PE count.

    Returns
    -------
    np.ndarray
        1D array of first-hit time indices for matching samples.
    """
    counts = compute_photon_counts(arr)
    mask = counts == pe_class
    if np.sum(mask) == 0:
        return np.array([])
    sub = arr[mask]
    first_hits = []
    for seq in sub:
        nonzero = np.where(seq > 0)[0]
        if len(nonzero) > 0:
            first_hits.append(nonzero[0])
    return np.array(first_hits)


def compute_classification_metrics(
    truth: np.ndarray, pred: np.ndarray
) -> Dict[str, float]:
    """Compute per-time-bin classification metrics.

    Treats each time bin as an independent binary classification
    (hit vs no-hit).

    Parameters
    ----------
    truth, pred:
        Integer label arrays of the same shape.

    Returns
    -------
    dict
        Keys: ``precision``, ``recall``, ``f1``, ``iou``.
    """
    t_bin = (truth.flatten() > 0).astype(int)
    p_bin = (pred.flatten() > 0).astype(int)
    return {
        "precision": float(precision_score(t_bin, p_bin, zero_division=0)),
        "recall": float(recall_score(t_bin, p_bin, zero_division=0)),
        "f1": float(f1_score(t_bin, p_bin, zero_division=0)),
        "iou": float(jaccard_score(t_bin, p_bin, zero_division=0)),
    }


# ---------------------------------------------------------------------------
# Confusion matrix (photon count level)
# ---------------------------------------------------------------------------

def plot_photon_count_confusion(
    truth: np.ndarray,
    pred: np.ndarray,
    save_path: str,
    max_pe: Optional[int] = None,
) -> np.ndarray:
    """Plot confusion matrix comparing per-sample photon counts.

    Parameters
    ----------
    truth, pred:
        Integer label arrays.
    save_path:
        Path to save the figure.
    max_pe:
        Maximum PE value to show on the matrix axes.

    Returns
    -------
    np.ndarray
        Raw-count confusion matrix.
    """
    t_counts = compute_photon_counts(truth)
    p_counts = compute_photon_counts(pred)

    if max_pe is None:
        max_pe = max(t_counts.max(), p_counts.max())

    labels = np.arange(0, max_pe + 1)
    cm = confusion_matrix(t_counts, p_counts, labels=labels)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_pct = np.nan_to_num(cm_pct)

    figsize = (14, 6) if max_pe <= 10 else (18, 8)
    annot_size = 9 if max_pe <= 10 else 7

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax1,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": annot_size},
    )
    ax1.set_title("Photon Count Confusion Matrix (Counts)")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")

    sns.heatmap(
        cm_pct, annot=True, fmt=".2f", cmap="Blues", ax=ax2,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": annot_size},
    )
    ax2.set_title("Photon Count Confusion Matrix (%)")
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")

    for ax in (ax1, ax2):
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return cm


# ---------------------------------------------------------------------------
# First-hit timing comparison
# ---------------------------------------------------------------------------

def plot_first_hit_comparison(
    truth: np.ndarray,
    pred: np.ndarray,
    save_dir: str,
    max_pe: int = 10,
) -> None:
    """Plot first-hit-time distributions for each PE class (truth vs pred).

    Parameters
    ----------
    truth, pred:
        Integer label arrays.
    save_dir:
        Directory for output plots.
    max_pe:
        Maximum PE class to analyse.
    """
    os.makedirs(save_dir, exist_ok=True)
    t_counts = compute_photon_counts(truth)
    p_counts = compute_photon_counts(pred)
    global_max = min(max_pe, max(t_counts.max(), p_counts.max()))

    for pe in range(1, global_max + 1):
        times_truth = extract_first_hit_times(truth, pe)
        times_pred = extract_first_hit_times(pred, pe)

        if len(times_truth) == 0 and len(times_pred) == 0:
            continue

        plt.figure(figsize=(10, 6))
        stats_lines = []

        if len(times_truth) > 0:
            plt.hist(
                times_truth, bins=100, alpha=0.5, density=True,
                label=f"Truth (n={len(times_truth)})", color="blue",
            )
            stats_lines.append(
                f"Truth: μ={np.mean(times_truth):.1f}, σ={np.std(times_truth):.1f}"
            )
        if len(times_pred) > 0:
            plt.hist(
                times_pred, bins=100, alpha=0.5, density=True,
                label=f"Pred (n={len(times_pred)})", color="red",
            )
            stats_lines.append(
                f"Pred:  μ={np.mean(times_pred):.1f}, σ={np.std(times_pred):.1f}"
            )

        plt.xlabel("First Hit Time (samples)")
        plt.ylabel("Density")
        plt.xlim([0, 1000])
        plt.title(f"First Hit Time for {pe} PE Events")
        plt.legend()
        plt.grid(True, alpha=0.3)

        if stats_lines:
            plt.text(
                0.8, 0.8, "\n".join(stats_lines),
                transform=plt.gca().transAxes, ha="right", va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(save_dir, f"first_hit_time_{pe}PE.png"), dpi=150
        )
        plt.close()
