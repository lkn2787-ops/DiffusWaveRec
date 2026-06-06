#!/usr/bin/env python3
"""Run the full waveform preprocessing pipeline.

Steps:
1. Load raw waveforms from a text file.
2. Apply filtering (bilateral or Fourier).
3. Estimate a peak-detection threshold from baseline noise.
4. Extract initial PE labels via peak-finding.
5. Save filtered waveforms and labels.

Examples
--------
.. code-block:: bash

    python scripts/preprocess_data.py \\
        --input_file raw_waveforms.txt \\
        --method bilateral \\
        --output_dir ./processed/
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np

from diffwave.preprocessing import (
    apply_bilateral_filter,
    compute_noise_threshold,
    make_labels,
    save_waveforms_txt,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess PMT waveforms and extract initial PE labels."
    )
    parser.add_argument("--input_file", type=str, required=True,
                        help="Path to raw waveform text file.")
    parser.add_argument(
        "--method", type=str, default="bilateral",
        choices=["bilateral", "fourier"],
        help="Filtering method.",
    )
    parser.add_argument("--output_dir", type=str, default="./processed")
    parser.add_argument("--threshold_factor", type=float, default=5.0)
    parser.add_argument("--num_samples", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load ---
    print(f"Loading {args.input_file} ...")
    waveforms = np.loadtxt(args.input_file)
    if args.num_samples is not None:
        waveforms = waveforms[:args.num_samples]
    print(f"Loaded {waveforms.shape[0]} waveforms.")

    # --- Filter ---
    if args.method == "bilateral":
        print("Applying bilateral filter ...")
        filtered = apply_bilateral_filter(waveforms)
    else:
        print("Applying Fourier filter ...")
        filtered = waveforms.copy()
        for i in range(len(filtered)):
            fft = np.fft.rfft(filtered[i])
            fft[50:] = 0
            filtered[i] = np.fft.irfft(fft, n=len(filtered[i]))

    # --- Threshold ---
    threshold, mu, sigma = compute_noise_threshold(
        filtered, threshold_factor=args.threshold_factor,
        plot_dir=args.output_dir,
    )
    print(f"Noise: μ={mu:.3f}, σ={sigma:.3f}, threshold={threshold:.3f}")

    # --- Label ---
    print("Extracting PE labels ...")
    labels = make_labels(filtered, threshold)
    n_pe = int(np.sum(labels))
    n_zero = int(np.sum(np.sum(labels, axis=1) == 0))
    print(f"Total PEs detected: {n_pe}, zero-PE waveforms: {n_zero}")

    # --- Save ---
    save_waveforms_txt(
        filtered, os.path.join(args.output_dir, "filtered_waveforms.txt")
    )
    save_waveforms_txt(
        labels, os.path.join(args.output_dir, "initial_labels.txt"), fmt="%d"
    )
    print(f"Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
