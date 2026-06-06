#!/usr/bin/env python3
"""Generate waveforms using a trained conditional diffusion model.

Supports three label modes:
- ``zeros`` — all-zero conditioning (produces noise-like outputs).
- ``single_peak`` — one PE hit at a specified position (test SPE response).
- ``file`` — loads labels from a text file (generates the corresponding waveforms).

Examples
--------
.. code-block:: bash

    # Generate with all-zero labels (pure noise test)
    python scripts/generate.py \\
        --weight_file checkpoints/epoch_50.weights.h5 \\
        --label_type zeros \\
        --num_samples 10000 \\
        --output_dir ./generated/noise/

    # Generate from a label file
    python scripts/generate.py \\
        --weight_file checkpoints/epoch_50.weights.h5 \\
        --label_type file \\
        --label_file labels.txt \\
        --num_samples 10000 \\
        --output_dir ./generated/from_labels/
"""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from diffwave.unet import build_unet
from diffwave.diffusion import GaussianDiffusion, DiffusionModel, parse_list_arg
from diffwave.labels import create_labels


# ---------------------------------------------------------------------------
# Batch generation helper
# ---------------------------------------------------------------------------

def generate_large_samples(
    model: DiffusionModel,
    total_samples: int,
    batch_size: int,
    labels: np.ndarray,
    waveform_length: int,
    waveform_channels: int = 1,
) -> np.ndarray:
    """Generate a large number of samples in batches.

    Parameters
    ----------
    model:
        A trained ``DiffusionModel``.
    total_samples:
        Total number of waveforms to generate.
    batch_size:
        Generation batch size.
    labels:
        Conditioning labels, shape ``(total_samples, waveform_length, 1)``.
    waveform_length:
        Length of each waveform in samples.
    waveform_channels:
        Number of waveform channels.

    Returns
    -------
    np.ndarray
        Generated waveforms, shape ``(total_samples, waveform_length, 1)``.
    """
    samples_list = []
    for i in range(0, total_samples, batch_size):
        current = min(batch_size, total_samples - i)
        charge_batch = labels[i:i + current]
        samples = model.generate_images(
            current, charge_batch, waveform_length, waveform_channels
        )
        samples_list.append(samples.numpy())
        print(f"Processed {i + current}/{total_samples} samples.")
    return np.concatenate(samples_list, axis=0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_examples(
    samples: np.ndarray, save_dir: str, n_examples: int = 6
) -> None:
    """Save a grid of example generated waveforms."""
    os.makedirs(save_dir, exist_ok=True)
    n = min(n_examples, len(samples))
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).flatten()
    for i in range(n):
        axes[i].plot(samples[i].squeeze(), "b-", lw=0.8)
        axes[i].set_title(f"Sample {i + 1}")
        axes[i].set_xlabel("Time [ns]")
        axes[i].set_ylabel("Amplitude")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "output_example.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate waveforms with a trained diffusion model."
    )
    parser.add_argument("--weight_file", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument(
        "--label_type", type=str, default="zeros",
        choices=["zeros", "single_peak", "file"],
    )
    parser.add_argument("--label_file", type=str, default=None)
    parser.add_argument("--peak_positions", type=str, default="500",
                        help="Comma-separated peak positions for single_peak mode.")
    parser.add_argument("--output_dir", type=str, default="./generated")
    parser.add_argument("--waveform_length", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.1)
    parser.add_argument("--widths", type=str, default="64,128,256,512")
    parser.add_argument("--has_attention", type=str, default="False,False,True,True")
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--norm_groups", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    widths = parse_list_arg(args.widths, int)
    has_attention = parse_list_arg(args.has_attention, bool)

    # Prepare labels
    if args.label_type == "file":
        if args.label_file is None:
            raise ValueError("--label_file required when label_type='file'")
        labels_raw = np.loadtxt(args.label_file)
        labels = labels_raw.reshape(
            labels_raw.shape[0], args.waveform_length, 1
        ).astype(np.float32)
        if args.num_samples > len(labels):
            args.num_samples = len(labels)
        labels = labels[:args.num_samples]
    else:
        peak_positions = (
            [int(x.strip()) for x in args.peak_positions.split(",")]
            if args.label_type == "single_peak" else None
        )
        labels = create_labels(
            args.label_type, args.num_samples, args.waveform_length, peak_positions
        )

    # Build model
    strategy = tf.distribute.MirroredStrategy()
    print(f"Devices: {strategy.num_replicas_in_sync}")
    global_batch_size = args.batch_size * strategy.num_replicas_in_sync

    with strategy.scope():
        network = build_unet(
            waveform_length=args.waveform_length, waveform_channels=1,
            widths=widths, has_attention=has_attention,
            num_res_blocks=args.num_res_blocks, norm_groups=args.norm_groups,
        )
        ema_network = build_unet(
            waveform_length=args.waveform_length, waveform_channels=1,
            widths=widths, has_attention=has_attention,
            num_res_blocks=args.num_res_blocks, norm_groups=args.norm_groups,
        )
        ema_network.set_weights(network.get_weights())

        gdf_util = GaussianDiffusion(
            beta_start=args.beta_start, beta_end=args.beta_end,
            timesteps=args.timesteps,
        )
        model = DiffusionModel(network, ema_network, args.timesteps, gdf_util)
        model.load_weights(args.weight_file)
        print("Model weights loaded.")

    # Generate
    generated = generate_large_samples(
        model, args.num_samples, global_batch_size, labels,
        args.waveform_length, 1,
    )

    # Save
    samples_flat = generated.reshape(generated.shape[0], -1)
    np.savetxt(
        os.path.join(args.output_dir, "diffusion_output.txt"),
        samples_flat, fmt="%.6f",
    )
    plot_examples(generated, args.output_dir)
    print(f"Saved {args.num_samples} waveforms to {args.output_dir}")


if __name__ == "__main__":
    main()
