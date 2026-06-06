#!/usr/bin/env python3
"""End-to-end quickstart for the DiffusionWaveRec iterative pipeline.

This script demonstrates the core workflow in miniature:
1. Generate synthetic training data
2. Extract initial rough PE labels
3. Train DFA1 (PE → waveform generation)
4. Generate synthetic waveforms with DFA1
5. Train DFB1 (waveform → PE reconstruction)
6. Evaluate reconstruction quality

All steps use small datasets for fast demo purposes.
"""

import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from diffwave.unet import build_unet
from diffwave.diffusion import GaussianDiffusion, DiffusionModel
from diffwave.data import load_waveform_dataset, create_dataset, LossHistoryCallback
from diffwave.labels import create_labels
from diffwave.preprocessing import apply_bilateral_filter, make_labels, compute_noise_threshold
from diffwave.evaluation import compute_classification_metrics

import tensorflow as tf
from tensorflow import keras


def run_demo() -> None:
    """Run a miniature iterative DFA/DFB pipeline demo."""

    work_dir = tempfile.mkdtemp(prefix="diffwave_demo_")
    print(f"Working directory: {work_dir}")

    # --- Hyperparameters (small for demo) ---
    N_SAMPLES = 200
    WAVEFORM_LENGTH = 1000
    EPOCHS = 3
    BATCH_SIZE = 32
    TIMESTEPS = 50  # reduced for speed

    # ------------------------------------------------------------------
    # Step 1: Generate synthetic training data
    # ------------------------------------------------------------------
    print("\n[1/6] Generating synthetic waveforms ...")
    np.random.seed(42)

    # Create simple PE labels: 0-3 photons, random positions
    labels = np.zeros((N_SAMPLES, WAVEFORM_LENGTH), dtype=np.float32)
    pe_counts = np.random.randint(0, 4, size=N_SAMPLES)
    for i, n_pe in enumerate(pe_counts):
        if n_pe > 0:
            positions = np.random.randint(100, 900, size=n_pe)
            for pos in positions:
                labels[i, pos] = 1.0

    # Generate simple Gaussian-pulse waveforms from labels
    waveforms = np.random.normal(0, 3.0, (N_SAMPLES, WAVEFORM_LENGTH)).astype(np.float32)
    t = np.arange(WAVEFORM_LENGTH)
    for i in range(N_SAMPLES):
        hit_positions = np.where(labels[i] > 0)[0]
        for pos in hit_positions:
            pulse = 40.0 * np.exp(-0.5 * ((t - pos) / 8.0) ** 2)
            waveforms[i] += pulse

    print(f"  Waveforms: {waveforms.shape}, mean PE: {pe_counts.mean():.1f}")

    # Save
    wf_file = os.path.join(work_dir, "waveforms.txt")
    lb_file = os.path.join(work_dir, "labels.txt")
    np.savetxt(wf_file, waveforms, fmt="%.4f")
    np.savetxt(lb_file, labels, fmt="%d")

    # ------------------------------------------------------------------
    # Step 2: Extract rough labels (simulate DFA1-data preprocessing)
    # ------------------------------------------------------------------
    print("\n[2/6] Extracting initial PE labels ...")
    filtered = apply_bilateral_filter(waveforms)
    threshold, _, _ = compute_noise_threshold(filtered)
    rough_labels = make_labels(filtered, threshold).astype(np.float32)
    print(f"  Rough labels: {int(np.sum(rough_labels))} hits detected")

    rough_lb_file = os.path.join(work_dir, "rough_labels.txt")
    np.savetxt(rough_lb_file, rough_labels, fmt="%d")

    # ------------------------------------------------------------------
    # Step 3: Train DFA1 (PE label → waveform)
    # ------------------------------------------------------------------
    print("\n[3/6] Training DFA1 (PE → waveform) ...")
    waveforms_ds, labels_ds = load_waveform_dataset(wf_file, rough_lb_file)
    train_ds, val_ds = create_dataset(waveforms_ds, labels_ds, BATCH_SIZE, val_split=0.2)

    network = build_unet(
        waveform_length=WAVEFORM_LENGTH, waveform_channels=1,
        widths=[32, 64, 128, 256], has_attention=[False, False, True, True],
        num_res_blocks=1, norm_groups=4,
    )
    ema_network = build_unet(
        waveform_length=WAVEFORM_LENGTH, waveform_channels=1,
        widths=[32, 64, 128, 256], has_attention=[False, False, True, True],
        num_res_blocks=1, norm_groups=4,
    )
    ema_network.set_weights(network.get_weights())

    gdf = GaussianDiffusion(beta_start=1e-4, beta_end=0.1, timesteps=TIMESTEPS)
    dfa_model = DiffusionModel(network, ema_network, TIMESTEPS, gdf)
    dfa_model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-4))

    dfa_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)
    print("  DFA1 training complete.")

    # ------------------------------------------------------------------
    # Step 4: Generate synthetic waveforms with DFA1
    # ------------------------------------------------------------------
    print("\n[4/6] Generating waveforms with DFA1 ...")
    gen_labels = labels[:100].reshape(100, WAVEFORM_LENGTH, 1).astype(np.float32)
    generated = dfa_model.generate_images(100, gen_labels, WAVEFORM_LENGTH, 1)
    print(f"  Generated: {generated.shape}")

    gen_wf_file = os.path.join(work_dir, "generated_waveforms.txt")
    np.savetxt(gen_wf_file, generated.numpy().reshape(100, -1), fmt="%.4f")

    # ------------------------------------------------------------------
    # Step 5: Train DFB1 (waveform → PE label) — swap roles
    # ------------------------------------------------------------------
    print("\n[5/6] Training DFB1 (waveform → PE) ...")
    # DFB: waveform = condition, label = target → swap
    gen_wf, true_lb = load_waveform_dataset(gen_wf_file, os.path.join(work_dir, "labels.txt"))
    gen_wf = gen_wf[:100]
    true_lb = true_lb[:100]

    # For DFB: images = labels (target), charges = waveforms (condition)
    train_ds_b, val_ds_b = create_dataset(true_lb, gen_wf, BATCH_SIZE, val_split=0.2)

    network_b = build_unet(
        waveform_length=WAVEFORM_LENGTH, waveform_channels=1,
        widths=[32, 64, 128, 256], has_attention=[False, False, True, True],
        num_res_blocks=1, norm_groups=4,
    )
    ema_network_b = build_unet(
        waveform_length=WAVEFORM_LENGTH, waveform_channels=1,
        widths=[32, 64, 128, 256], has_attention=[False, False, True, True],
        num_res_blocks=1, norm_groups=4,
    )
    ema_network_b.set_weights(network_b.get_weights())

    gdf_b = GaussianDiffusion(beta_start=1e-4, beta_end=0.1, timesteps=TIMESTEPS)
    dfb_model = DiffusionModel(network_b, ema_network_b, TIMESTEPS, gdf_b)
    dfb_model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-4))

    dfb_model.fit(train_ds_b, validation_data=val_ds_b, epochs=EPOCHS, verbose=1)
    print("  DFB1 training complete.")

    # ------------------------------------------------------------------
    # Step 6: Evaluate
    # ------------------------------------------------------------------
    print("\n[6/6] Evaluation ...")
    # Compare rough labels vs true labels
    metrics_rough = compute_classification_metrics(true_lb, rough_labels[:100])
    print(f"  Rough labels vs truth: precision={metrics_rough['precision']:.3f}, "
          f"recall={metrics_rough['recall']:.3f}, F1={metrics_rough['f1']:.3f}")

    print(f"\nDemo complete. Output in: {work_dir}")
    print("Run with larger N_SAMPLES and EPOCHS for real experiments.")


if __name__ == "__main__":
    run_demo()
