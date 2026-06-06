"""Waveform preprocessing: filtering, baseline estimation, and initial labeling.

These utilities are used in the first stage of the iterative pipeline
to produce rough PE labels from raw PMT waveforms.  Two filtering
strategies are supported:

- **Bilateral filter** — edge-preserving denoising via OpenCV.
- **Fourier filter** — frequency-domain filtering.

The extracted labels serve as the initial conditioning signal for
training the first DiffusionA (PE→waveform) model.
"""

import os
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

try:
    import cv2
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False

from scipy.signal import find_peaks
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def apply_bilateral_filter(
    waveforms: np.ndarray,
    d: int = 9,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply OpenCV bilateral filter to each waveform in a batch.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    d:
        Filter diameter.
    sigma_color:
        Filter sigma in intensity space.
    sigma_space:
        Filter sigma in coordinate space.

    Returns
    -------
    np.ndarray
        Filtered waveforms, same shape as input.
    """
    if not _HAS_CV2:
        raise ImportError(
            "opencv-python is required for bilateral filtering. "
            "Install with: pip install opencv-python"
        )
    filtered = []
    for row in waveforms:
        row_2d = row.astype(np.float32).reshape(-1, 1)
        filtered_2d = cv2.bilateralFilter(row_2d, d, sigma_color, sigma_space)
        filtered.append(filtered_2d.reshape(-1))
    return np.array(filtered)


# ---------------------------------------------------------------------------
# Noise characterisation
# ---------------------------------------------------------------------------

def compute_noise_threshold(
    waveforms: np.ndarray,
    baseline_start: int = 0,
    baseline_end: int = 100,
    threshold_factor: float = 5.0,
    plot_dir: Optional[str] = None,
) -> Tuple[float, float, float]:
    """Estimate a per-peak detection threshold from the baseline noise.

    Fits a Gaussian to the baseline ADC distribution and returns
    ``μ + threshold_factor × σ`` as the recommended peak threshold.

    Parameters
    ----------
    waveforms:
        2D waveform array.
    baseline_start, baseline_end:
        Sample indices defining the baseline region.
    threshold_factor:
        Number of standard deviations above the mean for the threshold.
    plot_dir:
        If provided, save a diagnostic plot here.

    Returns
    -------
    tuple
        ``(threshold, mu, sigma)``.
    """
    noise = waveforms[:, baseline_start:baseline_end].flatten()
    mu0, sigma0 = float(np.mean(noise)), float(np.std(noise))

    # Auto bin width (Freedman–Diaconis)
    q25, q75 = np.percentile(noise, [25, 75])
    iqr = q75 - q25
    n = noise.size
    bin_width = 2 * iqr / (n ** (1 / 3)) if iqr != 0 else 3.5 * sigma0 / (n ** (1 / 3))
    bins = np.arange(noise.min(), noise.max() + bin_width, bin_width)
    counts, edges = np.histogram(noise, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2

    def _gauss(x, A, mu, sigma):
        return A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

    try:
        popt, _ = curve_fit(
            _gauss, centers, counts, p0=[1.0, mu0, sigma0], maxfev=20000
        )
        _, mu_fit, sigma_fit = popt
    except Exception:
        mu_fit, sigma_fit = mu0, sigma0

    threshold = float(mu_fit + threshold_factor * sigma_fit)

    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        plt.figure(figsize=(8, 5))
        plt.hist(
            noise, bins=bins, density=True, alpha=0.6,
            color="skyblue", edgecolor="gray",
        )
        x = np.linspace(centers.min(), centers.max(), 500)
        plt.plot(x, _gauss(x, 1.0, mu_fit, sigma_fit), "r-", lw=2,
                 label=f"μ={mu_fit:.3f}, σ={sigma_fit:.3f}")
        plt.axvline(threshold, color="m", linestyle=":",
                    label=f"Th={threshold:.3f}")
        plt.xlabel("ADC")
        plt.ylabel("Density")
        plt.title("Noise Distribution")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(plot_dir, "noise_threshold.png"), dpi=150)
        plt.close()

    return threshold, mu_fit, sigma_fit


# ---------------------------------------------------------------------------
# Label extraction
# ---------------------------------------------------------------------------

def make_labels(
    waveforms: np.ndarray, threshold: float
) -> np.ndarray:
    """Extract binary PE labels via peak-finding.

    For each waveform, ``find_peaks`` is called and the detected peak
    positions are set to 1 in the output label array.

    Parameters
    ----------
    waveforms:
        2D waveform array.
    threshold:
        Minimum peak height.

    Returns
    -------
    np.ndarray
        Binary label array, same shape as ``waveforms``.
    """
    labels = np.zeros_like(waveforms)
    for i, wf in enumerate(waveforms):
        peaks, _ = find_peaks(wf, height=threshold)
        labels[i, peaks] = 1
    return labels


def estimate_initial_labels(
    waveforms: np.ndarray,
    method: str = "bilateral",
    threshold: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Full pipeline: filter, estimate threshold, extract labels.

    Parameters
    ----------
    waveforms:
        Raw 2D waveforms.
    method:
        ``"bilateral"`` or ``"fourier"``.
    threshold:
        Peak threshold.  If ``None``, it is estimated automatically.

    Returns
    -------
    tuple
        ``(labels, threshold)``.
    """
    if method == "bilateral":
        filtered = apply_bilateral_filter(waveforms)
    elif method == "fourier":
        # Fourier filtering placeholder — apply FFT low-pass
        filtered = waveforms.copy()
        for i in range(len(filtered)):
            fft = np.fft.rfft(filtered[i])
            fft[50:] = 0  # simple low-pass
            filtered[i] = np.fft.irfft(fft, n=len(filtered[i]))
    else:
        raise ValueError(f"Unknown method: {method!r}")

    if threshold is None:
        threshold, _, _ = compute_noise_threshold(filtered)

    labels = make_labels(filtered, threshold)
    return labels, threshold


# ---------------------------------------------------------------------------
# I/O helper
# ---------------------------------------------------------------------------

def save_waveforms_txt(
    data: np.ndarray, filepath: str, fmt: str = "%.6f"
) -> None:
    """Save a waveform array to a space-separated text file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    np.savetxt(filepath, data, fmt=fmt)
    print(f"Saved {data.shape} to {filepath}")
