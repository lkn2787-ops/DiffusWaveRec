#!/usr/bin/env python3
"""Train a conditional diffusion model for DFA or DFB mode.

**DFA mode** (PE → waveform):
    The model learns to generate realistic waveforms conditioned on
    PE hit-time labels.  This is the first stage of each iteration.

**DFB mode** (waveform → PE):
    The model learns to reconstruct PE sequences from waveforms.
    The input/output roles are swapped compared to DFA.

Examples
--------
.. code-block:: bash

    # Train DiffusionA1 (PE → waveform generation)
    python scripts/train.py \\
        --mode DFA \\
        --waveform_file data/waveforms.txt \\
        --label_file data/labels.txt \\
        --exp_name DiffusionA1 \\
        --epochs 50

    # Train DiffusionB1 (waveform → PE reconstruction)
    python scripts/train.py \\
        --mode DFB \\
        --waveform_file generated/waveforms.txt \\
        --label_file generated/labels.txt \\
        --exp_name DiffusionB1 \\
        --epochs 50
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras

from diffwave.unet import build_unet
from diffwave.diffusion import GaussianDiffusion, DiffusionModel, parse_list_arg
from diffwave.data import load_waveform_dataset, create_dataset, LossHistoryCallback


def print_config(args, widths, has_attention, global_batch_size, n_samples):
    """Print a formatted training configuration summary."""
    print("\n" + "=" * 70)
    print(" Training Configuration ".center(70, "="))
    print("=" * 70)
    print(f"{'Experiment':<25}: {args.exp_name}")
    print(f"{'Mode':<25}: {args.mode}")
    print(f"{'Output directory':<25}: {os.path.abspath(args.exp_name)}")
    print(f"{'Total samples':<25}: {n_samples}")
    print(f"{'Validation split':<25}: {args.val_split}")
    print(f"{'Global batch size':<25}: {global_batch_size}")
    print(f"{'Epochs':<25}: {args.epochs}")
    print(f"{'Learning rate':<25}: {args.learning_rate}")
    print(f"{'Timesteps':<25}: {args.timesteps}")
    print(f"{'UNet widths':<25}: {widths}")
    print(f"{'Attention':<25}: {has_attention}")
    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a conditional diffusion model (DFA or DFB)."
    )
    parser.add_argument(
        "--mode", type=str, required=True, choices=["DFA", "DFB"],
        help="DFA: PE→waveform generation. DFB: waveform→PE reconstruction.",
    )
    parser.add_argument("--waveform_file", type=str, required=True)
    parser.add_argument("--label_file", type=str, required=True)
    parser.add_argument("--exp_name", type=str, default="DiffusionExp",
                        help="Experiment name / output directory.")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--norm_groups", type=int, default=8)
    parser.add_argument("--widths", type=str, default="64,128,256,512")
    parser.add_argument("--has_attention", type=str, default="False,False,True,True")
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.1)
    args = parser.parse_args()

    widths = parse_list_arg(args.widths, int)
    has_attention = parse_list_arg(args.has_attention, bool)
    if len(widths) != len(has_attention):
        raise ValueError("widths and has_attention must have the same length")

    os.makedirs(args.exp_name, exist_ok=True)

    # Load data
    waveforms, labels = load_waveform_dataset(
        args.waveform_file, args.label_file, args.num_samples
    )

    if args.mode == "DFA":
        # DFA: waveform = target, label = condition
        images, charges = waveforms, labels
    else:
        # DFB: waveform = condition, label = target (swap)
        charges, images = waveforms, labels

    waveform_length = images.shape[1]

    # Distributed strategy
    strategy = tf.distribute.MirroredStrategy()
    print(f"Number of devices: {strategy.num_replicas_in_sync}")
    global_batch_size = args.batch_size * strategy.num_replicas_in_sync

    print_config(args, widths, has_attention, global_batch_size, images.shape[0])

    train_ds, val_ds = create_dataset(
        images, charges, global_batch_size, val_split=args.val_split
    )

    with strategy.scope():
        network = build_unet(
            waveform_length=waveform_length,
            waveform_channels=1,
            widths=widths,
            has_attention=has_attention,
            num_res_blocks=args.num_res_blocks,
            norm_groups=args.norm_groups,
        )
        ema_network = build_unet(
            waveform_length=waveform_length,
            waveform_channels=1,
            widths=widths,
            has_attention=has_attention,
            num_res_blocks=args.num_res_blocks,
            norm_groups=args.norm_groups,
        )
        ema_network.set_weights(network.get_weights())

        gdf_util = GaussianDiffusion(
            beta_start=args.beta_start,
            beta_end=args.beta_end,
            timesteps=args.timesteps,
        )
        model = DiffusionModel(
            network=network,
            ema_network=ema_network,
            timesteps=args.timesteps,
            gdf_util=gdf_util,
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate)
        )

    # Callbacks
    ckpt_dir = os.path.join(args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    loss_callback = LossHistoryCallback(save_dir=args.exp_name)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(ckpt_dir, "epoch_{epoch}.weights.h5"),
                save_weights_only=True,
                verbose=1,
            ),
            loss_callback,
            keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: loss_callback.plot()
            ),
        ],
    )

    print(f"Training complete. Outputs saved to {args.exp_name}")


if __name__ == "__main__":
    main()
