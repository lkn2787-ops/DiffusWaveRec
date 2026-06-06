"""UNet architecture for 1D conditional diffusion models.

This module provides the core neural network used in both the forward
(PE→waveform) and reverse (waveform→PE) diffusion processes.  The UNet
uses time-conditioned residual blocks, self-attention at higher levels,
and a conditioning input for PE labels or waveforms.

Architecture summary::

    Input → Conv(32) + ChargeEmbed → [TimeEmbedding]
    ↓
    Encoder (4 levels): ResidualBlock(×2) [+ Attention] → DownSample
    ↓
    Bottleneck: ResidualBlock + Attention + ResidualBlock
    ↓
    Decoder (4 levels): SkipConcat → ResidualBlock(×3) [+ Attention] → UpSample
    ↓
    GroupNorm → Swish → Conv(1) → Output
"""

import math
from typing import Callable, List, Optional

import tensorflow as tf
from tensorflow import keras
from keras import layers


# ---------------------------------------------------------------------------
# Initializer
# ---------------------------------------------------------------------------

def _kernel_init(scale: float) -> keras.initializers.VarianceScaling:
    """Variance-scaling initializer, safe for scale=0."""
    scale = max(scale, 1e-10)
    return keras.initializers.VarianceScaling(
        scale, mode="fan_avg", distribution="uniform"
    )


# ---------------------------------------------------------------------------
# Attention block
# ---------------------------------------------------------------------------

class AttentionBlock(layers.Layer):
    """Multi-head self-attention with GroupNormalization.

    Parameters
    ----------
    units:
        Number of feature channels.
    groups:
        Number of groups for GroupNormalization (default 8).
    """

    def __init__(self, units: int, groups: int = 8, **kwargs) -> None:
        super().__init__(**kwargs)
        self.units = units
        self.groups = groups
        self.norm = layers.GroupNormalization(groups=groups)
        self.query = layers.Dense(units, kernel_initializer=_kernel_init(1.0))
        self.key = layers.Dense(units, kernel_initializer=_kernel_init(1.0))
        self.value = layers.Dense(units, kernel_initializer=_kernel_init(1.0))
        self.proj = layers.Dense(units, kernel_initializer=_kernel_init(0.0))

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        scale = tf.cast(self.units, tf.float32) ** (-0.5)
        x = self.norm(inputs)
        q, k, v = self.query(x), self.key(x), self.value(x)
        attn = tf.einsum("bsc,bSc->bsS", q, k) * scale
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.einsum("bsS,bSc->bsc", attn, v)
        return inputs + out


# ---------------------------------------------------------------------------
# Time embedding
# ---------------------------------------------------------------------------

class TimeEmbedding(layers.Layer):
    """Sinusoidal time-step embedding (transformer-style).

    Parameters
    ----------
    dim:
        Output embedding dimension.
    """

    def __init__(self, dim: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.dim = dim
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        self.emb = tf.exp(tf.range(half_dim, dtype=tf.float32) * -emb)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        inputs = tf.cast(inputs, tf.float32)
        emb = inputs[:, None] * self.emb[None, :]
        return tf.concat([tf.sin(emb), tf.cos(emb)], axis=-1)


# ---------------------------------------------------------------------------
# Residual block (time-conditioned)
# ---------------------------------------------------------------------------

def _residual_block(
    width: int,
    groups: int = 8,
    activation_fn: Callable = keras.activations.swish,
) -> Callable:
    """Time-conditioned residual block with GroupNorm and Swish.

    Parameters
    ----------
    width:
        Number of output channels.
    groups:
        GroupNorm groups.
    activation_fn:
        Activation function (default Swish).
    """

    def apply(inputs):
        x, t = inputs
        input_width = x.shape[2]

        # Project shortcut if channel count changes
        if input_width == width:
            residual = x
        else:
            residual = layers.Conv1D(
                width, kernel_size=1, kernel_initializer=_kernel_init(1.0)
            )(x)

        # Time embedding
        temb = activation_fn(t)
        temb = layers.Dense(width, kernel_initializer=_kernel_init(1.0))(temb)[
            :, None, :
        ]

        # First conv block
        x = layers.GroupNormalization(groups=groups)(x)
        x = activation_fn(x)
        x = layers.Conv1D(
            width, kernel_size=3, padding="same",
            kernel_initializer=_kernel_init(1.0),
        )(x)

        # Add time, then second conv block
        x = layers.Add()([x, temb])
        x = layers.GroupNormalization(groups=groups)(x)
        x = activation_fn(x)
        x = layers.Conv1D(
            width, kernel_size=3, padding="same",
            kernel_initializer=_kernel_init(0.0),
        )(x)

        return layers.Add()([x, residual])

    return apply


# ---------------------------------------------------------------------------
# Downsampling / upsampling
# ---------------------------------------------------------------------------

def _downsample(width: int) -> Callable:
    """Strided convolution for spatial downsampling."""

    def apply(x):
        return layers.Conv1D(
            width, kernel_size=3, strides=2, padding="same",
            kernel_initializer=_kernel_init(1.0),
        )(x)

    return apply


def _upsample(width: int) -> Callable:
    """Upsampling (nearest-neighbour) followed by convolution."""

    def apply(x):
        x = layers.UpSampling1D(size=2)(x)
        return layers.Conv1D(
            width, kernel_size=3, padding="same",
            kernel_initializer=_kernel_init(1.0),
        )(x)

    return apply


def _time_mlp(
    units: int, activation_fn: Callable = keras.activations.swish
) -> Callable:
    """Two-layer MLP for time embedding projection."""

    def apply(inputs):
        temb = layers.Dense(
            units, activation=activation_fn, kernel_initializer=_kernel_init(1.0)
        )(inputs)
        temb = layers.Dense(units, kernel_initializer=_kernel_init(1.0))(temb)
        return temb

    return apply


# ---------------------------------------------------------------------------
# UNet builder
# ---------------------------------------------------------------------------

def build_unet(
    waveform_length: int,
    waveform_channels: int = 1,
    widths: Optional[List[int]] = None,
    has_attention: Optional[List[bool]] = None,
    num_res_blocks: int = 2,
    norm_groups: int = 8,
    activation_fn: Callable = keras.activations.swish,
) -> keras.Model:
    """Build a 1D conditional UNet for diffusion waveform modelling.

    The model takes three inputs:
    - ``waveform_input``: ``(batch, waveform_length, waveform_channels)``
    - ``time_input``: ``(batch,)`` — diffusion time-step
    - ``charge_input``: ``(batch, waveform_length, 1)`` — conditioning signal
      (PE labels for DFA mode, waveforms for DFB mode)

    Parameters
    ----------
    waveform_length:
        Number of time samples per waveform.
    waveform_channels:
        Number of input channels (default 1).
    widths:
        Channel widths for each UNet level.  Default:
        ``[64, 128, 256, 512]``.
    has_attention:
        Whether to apply self-attention at each level.  Default:
        ``[False, False, True, True]`` (attention on the deepest 2 levels).
    num_res_blocks:
        Number of residual blocks per level (default 2).
    norm_groups:
        GroupNormalization groups (default 8).
    activation_fn:
        Activation function (default Swish).

    Returns
    -------
    keras.Model
        A three-input, single-output Keras functional model.
    """
    if widths is None:
        widths = [64, 128, 256, 512]
    if has_attention is None:
        has_attention = [False, False, True, True]

    if len(widths) != len(has_attention):
        raise ValueError(
            f"widths and has_attention must have the same length, "
            f"got {len(widths)} vs {len(has_attention)}"
        )

    # --- Inputs ---
    waveform_input = layers.Input(
        shape=(waveform_length, waveform_channels), name="waveform_input"
    )
    time_input = keras.Input(shape=(), dtype=tf.int64, name="time_input")
    charge_input = layers.Input(
        shape=(waveform_length, 1), name="charge_input"
    )

    # --- Condition embedding ---
    charge_embedded = layers.Dense(32, activation="swish")(charge_input)
    charge_embedded = layers.Reshape((waveform_length, 32))(charge_embedded)

    # --- Initial projection ---
    x = layers.Conv1D(
        32, kernel_size=3, padding="same", kernel_initializer=_kernel_init(1.0)
    )(waveform_input)
    x = layers.Concatenate(axis=-1)([x, charge_embedded])

    # --- Time embedding ---
    temb = TimeEmbedding(dim=widths[0] * 4)(time_input)
    temb = _time_mlp(units=widths[0] * 4, activation_fn=activation_fn)(temb)

    skips = [x]

    # --- Encoder (downsampling) ---
    for i in range(len(widths)):
        for _ in range(num_res_blocks):
            x = _residual_block(
                widths[i], groups=norm_groups, activation_fn=activation_fn
            )([x, temb])
            if has_attention[i]:
                x = AttentionBlock(widths[i], groups=norm_groups)(x)
            skips.append(x)
        if i != len(widths) - 1:
            x = _downsample(widths[i])(x)
            skips.append(x)

    # --- Bottleneck ---
    x = _residual_block(
        widths[-1], groups=norm_groups, activation_fn=activation_fn
    )([x, temb])
    x = AttentionBlock(widths[-1], groups=norm_groups)(x)
    x = _residual_block(
        widths[-1], groups=norm_groups, activation_fn=activation_fn
    )([x, temb])

    # --- Decoder (upsampling) ---
    for i in reversed(range(len(widths))):
        for _ in range(num_res_blocks + 1):
            x = layers.Concatenate(axis=-1)([x, skips.pop()])
            x = _residual_block(
                widths[i], groups=norm_groups, activation_fn=activation_fn
            )([x, temb])
            if has_attention[i]:
                x = AttentionBlock(widths[i], groups=norm_groups)(x)
        if i != 0:
            x = _upsample(widths[i])(x)

    # --- Output head ---
    x = layers.GroupNormalization(groups=norm_groups)(x)
    x = activation_fn(x)
    x = layers.Conv1D(
        1, kernel_size=3, padding="same", kernel_initializer=_kernel_init(0.0)
    )(x)

    return keras.Model(
        [waveform_input, time_input, charge_input], x, name="unet"
    )
