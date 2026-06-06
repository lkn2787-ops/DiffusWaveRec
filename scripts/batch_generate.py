#!/usr/bin/env python3
"""Batch waveform generation for next-round training data.

This script processes a subset of a large label file (defined by
``--start_idx`` and ``--end_idx``) and generates the corresponding
waveforms.  It is designed to be launched as multiple parallel Slurm
jobs, each handling a chunk of the labels, to scale waveform generation
to millions of samples.

Examples
--------
.. code-block:: bash

    # Generate waveforms for labels [0, 50000)
    python scripts/batch_generate.py \\
        --weight_file checkpoints/epoch_50.weights.h5 \\
        --label_file labels.txt \\
        --start_idx 0 --end_idx 50000 \\
        --output_dir ./batch_output/chunk_0/

    # Next chunk
    python scripts/batch_generate.py \\
        --weight_file checkpoints/epoch_50.weights.h5 \\
        --label_file labels.txt \\
        --start_idx 50000 --end_idx 100000 \\
        --output_dir ./batch_output/chunk_1/
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np
import tensorflow as tf

from diffwave.unet import build_unet
from diffwave.diffusion import GaussianDiffusion, DiffusionModel, parse_list_arg
from diffwave.labels import generate_large_samples as _generate_large_samples  # reuse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch waveform generation (label-chunk mode)."
    )
    parser.add_argument("--weight_file", type=str, required=True)
    parser.add_argument("--label_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, required=True)
    parser.add_argument("--waveform_length", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.1)
    parser.add_argument("--widths", type=str, default="64,128,256,512")
    parser.add_argument("--has_attention", type=str, default="False,False,True,True")
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--norm_groups", type=int, default=8)
    args = parser.parse_args()

    if args.start_idx >= args.end_idx:
        raise ValueError("start_idx must be < end_idx")

    os.makedirs(args.output_dir, exist_ok=True)
    widths = parse_list_arg(args.widths, int)
    has_attention = parse_list_arg(args.has_attention, bool)

    # Load label chunk
    labels_raw = np.loadtxt(args.label_file)
    labels = labels_raw.reshape(
        labels_raw.shape[0], args.waveform_length, 1
    ).astype(np.float32)
    labels = labels[args.start_idx:args.end_idx]
    total = len(labels)
    print(f"Label chunk: [{args.start_idx}, {args.end_idx}), {total} samples")

    # Build model
    strategy = tf.distribute.MirroredStrategy()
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

    # Generate
    samples_list = []
    for i in range(0, total, global_batch_size):
        current = min(global_batch_size, total - i)
        charge_batch = labels[i:i + current]
        samples = model.generate_images(
            current, charge_batch, args.waveform_length, 1
        )
        samples_list.append(samples.numpy())
        print(f"  {i + current}/{total}")

    generated = np.concatenate(samples_list, axis=0)
    out_path = os.path.join(args.output_dir, "generated_waveforms.txt")
    np.savetxt(out_path, generated.reshape(generated.shape[0], -1), fmt="%.6f")
    print(f"Saved {total} waveforms to {out_path}")


if __name__ == "__main__":
    main()
