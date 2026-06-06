"""Data loading, preprocessing, and tf.data pipeline utilities.

Provides functions for loading waveform/label text files, building
efficient ``tf.data.Dataset`` pipelines, and the ``LossHistoryCallback``
for tracking training progress.
"""

import os
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def load_waveform_dataset(
    waveform_path: str,
    label_path: str,
    num_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load waveform and label arrays from space-separated text files.

    Parameters
    ----------
    waveform_path:
        Path to waveform text file (one sample per row).
    label_path:
        Path to label text file (one sample per row).
    num_samples:
        If set, only load the first ``num_samples`` rows.

    Returns
    -------
    tuple
        ``(waveforms, labels)`` — both 2D ``np.ndarray``.
    """
    waveforms = np.loadtxt(waveform_path)
    labels = np.loadtxt(label_path)
    if num_samples is not None:
        waveforms = waveforms[:num_samples]
        labels = labels[:num_samples]
    print(f"Loaded waveforms: {waveforms.shape}, labels: {labels.shape}")
    return waveforms, labels


# ---------------------------------------------------------------------------
# tf.data preprocessing
# ---------------------------------------------------------------------------

def preprocess_waveform(
    waveform: tf.Tensor, label: tf.Tensor
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Cast and reshape a single waveform/label pair for model input.

    Parameters
    ----------
    waveform:
        1D tensor of shape ``(L,)``.
    label:
        1D tensor of shape ``(L,)``.

    Returns
    -------
    tuple
        ``(waveform, label)`` reshaped to ``(L, 1)``.
    """
    waveform = tf.expand_dims(waveform, axis=-1)
    waveform = tf.cast(waveform, tf.float32)
    label = tf.cast(tf.expand_dims(label, axis=-1), tf.float32)
    return waveform, label


def create_dataset(
    waveforms: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    val_split: float = 0.1,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create training and validation ``tf.data.Dataset`` objects.

    Parameters
    ----------
    waveforms:
        2D array of shape ``(n_samples, n_timepoints)``.
    labels:
        2D array of shape ``(n_samples, n_timepoints)``.
    batch_size:
        Global batch size.
    shuffle:
        Shuffle the training set (default True).
    val_split:
        Fraction of data reserved for validation.

    Returns
    -------
    tuple
        ``(train_ds, val_ds)``.
    """
    n = waveforms.shape[0]
    idx = np.arange(n)
    rng = np.random.RandomState(42)
    rng.shuffle(idx)
    split = int(n * (1.0 - val_split))
    train_idx, val_idx = idx[:split], idx[split:]

    train_ds = tf.data.Dataset.from_tensor_slices(
        (waveforms[train_idx], labels[train_idx])
    )
    val_ds = tf.data.Dataset.from_tensor_slices(
        (waveforms[val_idx], labels[val_idx])
    )

    train_ds = train_ds.map(preprocess_waveform, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(preprocess_waveform, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        train_ds = train_ds.shuffle(buffer_size=len(train_idx))
    train_ds = train_ds.batch(batch_size, drop_remainder=True).prefetch(
        tf.data.AUTOTUNE
    )
    val_ds = val_ds.batch(batch_size, drop_remainder=True).prefetch(
        tf.data.AUTOTUNE
    )

    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Callback: Loss history
# ---------------------------------------------------------------------------

class LossHistoryCallback(keras.callbacks.Callback):
    """Keras callback that logs per-epoch loss to a file and plots curves.

    Parameters
    ----------
    save_dir:
        Directory for ``loss_values.txt`` and ``loss_curve.png``.
    """

    def __init__(self, save_dir: str = "loss_plots") -> None:
        super().__init__()
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.train_losses: list = []
        self.val_losses: list = []
        self.loss_file_path = os.path.join(save_dir, "loss_values.txt")

    def on_train_begin(self, logs: Optional[dict] = None) -> None:
        self.train_losses.clear()
        self.val_losses.clear()
        with open(self.loss_file_path, "w") as f:
            f.write("Epoch,Train_Loss,Val_Loss\n")

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        logs = logs or {}
        train_loss = logs.get("loss")
        val_loss = logs.get("val_loss")
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        with open(self.loss_file_path, "a") as f:
            f.write(f"{epoch + 1},{train_loss:.6f},{val_loss:.6f}\n")

    def plot(self) -> None:
        """Generate and save a loss curve plot."""
        epochs = range(1, len(self.train_losses) + 1)
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.train_losses, label="Training Loss")
        plt.plot(epochs, self.val_losses, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(
            os.path.join(self.save_dir, "loss_curve.png"), bbox_inches="tight"
        )
        plt.close()
