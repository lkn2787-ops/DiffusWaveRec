"""Gaussian diffusion process and conditional diffusion model wrapper.

This module provides:

- ``GaussianDiffusion`` — Linear beta-schedule diffusion with forward
  (q_sample) and reverse (p_sample) sampling operations.
- ``DiffusionModel`` — Keras ``Model`` wrapper that combines a UNet
  denoiser with the diffusion schedule for training and inference.
- ``parse_list_arg`` — Utility for parsing comma-separated CLI arguments.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow import keras


# ===========================================================================
# Gaussian diffusion schedule (DDPM)
# ===========================================================================

class GaussianDiffusion:
    """Linear-schedule Gaussian diffusion process (DDPM).

    Implements the forward noising process q(x_t | x_0) and the reverse
    sampling process p(x_{t-1} | x_t) with learned noise prediction.

    Parameters
    ----------
    beta_start:
        Starting value of the linear beta schedule.
    beta_end:
        Ending value of the linear beta schedule.
    timesteps:
        Total number of diffusion steps T.
    clip_min, clip_max:
        Value range for clipping denoised predictions.
    """

    def __init__(
        self,
        beta_start: float = 1e-4,
        beta_end: float = 0.1,
        timesteps: int = 200,
        clip_min: float = -100.0,
        clip_max: float = 10000.0,
    ) -> None:
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.timesteps = timesteps
        self.clip_min = clip_min
        self.clip_max = clip_max

        # Linear beta schedule
        betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        self.betas = tf.constant(betas, dtype=tf.float32)
        self.alphas_cumprod = tf.constant(alphas_cumprod, dtype=tf.float32)
        self.alphas_cumprod_prev = tf.constant(alphas_cumprod_prev, dtype=tf.float32)

        # Pre-computed coefficients
        self.sqrt_alphas_cumprod = tf.constant(
            np.sqrt(alphas_cumprod), dtype=tf.float32
        )
        self.sqrt_one_minus_alphas_cumprod = tf.constant(
            np.sqrt(1.0 - alphas_cumprod), dtype=tf.float32
        )
        self.sqrt_recip_alphas_cumprod = tf.constant(
            np.sqrt(1.0 / alphas_cumprod), dtype=tf.float32
        )
        self.sqrt_recipm1_alphas_cumprod = tf.constant(
            np.sqrt(1.0 / alphas_cumprod - 1), dtype=tf.float32
        )

        # Posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.posterior_variance = tf.constant(posterior_variance, dtype=tf.float32)
        self.posterior_log_variance_clipped = tf.constant(
            np.log(np.maximum(posterior_variance, 1e-20)), dtype=tf.float32
        )
        self.posterior_mean_coef1 = tf.constant(
            betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
            dtype=tf.float32,
        )
        self.posterior_mean_coef2 = tf.constant(
            (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod),
            dtype=tf.float32,
        )

    # ---- Internal helpers ----

    def _extract(
        self, a: tf.Tensor, t: tf.Tensor, x_shape: tf.Tensor
    ) -> tf.Tensor:
        """Gather coefficients for the given time-steps and reshape to (B,1,1)."""
        batch_size = x_shape[0]
        out = tf.gather(a, t)
        return tf.reshape(out, [batch_size, 1, 1])

    # ---- Forward diffusion ----

    def q_sample(
        self, x_start: tf.Tensor, t: tf.Tensor, noise: tf.Tensor
    ) -> tf.Tensor:
        """Forward diffusion: x_t = sqrt(ᾱ_t)·x_0 + sqrt(1-ᾱ_t)·ε."""
        shape = tf.shape(x_start)
        return (
            self._extract(self.sqrt_alphas_cumprod, t, shape) * x_start
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, shape) * noise
        )

    # ---- Reverse diffusion helper ----

    def predict_start_from_noise(
        self, x_t: tf.Tensor, t: tf.Tensor, noise: tf.Tensor
    ) -> tf.Tensor:
        """Recover x_0 estimate from predicted noise."""
        shape = tf.shape(x_t)
        return (
            self._extract(self.sqrt_recip_alphas_cumprod, t, shape) * x_t
            - self._extract(self.sqrt_recipm1_alphas_cumprod, t, shape) * noise
        )

    def q_posterior(
        self, x_start: tf.Tensor, x_t: tf.Tensor, t: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Compute the posterior q(x_{t-1} | x_t, x_0)."""
        shape = tf.shape(x_t)
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, shape) * x_start
            + self._extract(self.posterior_mean_coef2, t, shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, shape)
        posterior_log_variance = self._extract(
            self.posterior_log_variance_clipped, t, shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance

    def p_mean_variance(
        self,
        pred_noise: tf.Tensor,
        x: tf.Tensor,
        t: tf.Tensor,
        clip_denoised: bool = True,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Compute the mean and variance of p(x_{t-1} | x_t)."""
        x_recon = self.predict_start_from_noise(x, t=t, noise=pred_noise)
        if clip_denoised:
            x_recon = tf.clip_by_value(x_recon, self.clip_min, self.clip_max)
        return self.q_posterior(x_start=x_recon, x_t=x, t=t)

    # ---- Sampling step ----

    def p_sample(
        self,
        pred_noise: tf.Tensor,
        x: tf.Tensor,
        t: tf.Tensor,
        clip_denoised: bool = True,
    ) -> tf.Tensor:
        """Single reverse-diffusion step: sample x_{t-1} ~ p(x_{t-1} | x_t)."""
        model_mean, _, model_log_variance = self.p_mean_variance(
            pred_noise, x=x, t=t, clip_denoised=clip_denoised
        )
        noise = tf.random.normal(shape=tf.shape(x), dtype=x.dtype)
        # No noise when t == 0
        nonzero_mask = tf.reshape(
            1.0 - tf.cast(tf.equal(t, 0), tf.float32),
            [tf.shape(x)[0], 1, 1],
        )
        return model_mean + nonzero_mask * tf.exp(0.5 * model_log_variance) * noise


# ===========================================================================
# Diffusion model wrapper (Keras Model)
# ===========================================================================

class DiffusionModel(keras.Model):
    """Keras Model wrapper for conditional diffusion training and inference.

    Wraps a UNet denoiser with a GaussianDiffusion schedule, an EMA
    (exponential moving average) copy of the network, and methods for
    both training (``train_step`` / ``test_step``) and inference
    (``generate_images``).

    Parameters
    ----------
    network:
        The trainable UNet denoiser.
    ema_network:
        An identical UNet for EMA weight averaging.
    timesteps:
        Total diffusion steps T.
    gdf_util:
        A ``GaussianDiffusion`` instance.
    ema:
        EMA decay rate (default 0.999).
    """

    def __init__(
        self,
        network: keras.Model,
        ema_network: keras.Model,
        timesteps: int,
        gdf_util: GaussianDiffusion,
        ema: float = 0.999,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.network = network
        self.ema_network = ema_network
        self.timesteps = timesteps
        self.gdf_util = gdf_util
        self.ema = ema
        self.loss_metric = keras.metrics.Mean(name="loss")

    # ---- Forward pass ----

    def call(
        self,
        inputs: Union[tf.Tensor, List[tf.Tensor], Tuple[tf.Tensor, ...]],
        training: bool = False,
    ) -> tf.Tensor:
        """Forward pass through the UNet.

        Accepts 1, 2, or 3 inputs: (waveform_input, [time_input], [charge_input]).
        When time_input is absent, t=0 is assumed.
        When charge_input is absent, an all-zero conditioning signal is used.
        """
        if isinstance(inputs, tf.Tensor):
            waveform_input = inputs
            batch_size = tf.shape(waveform_input)[0]
            time_input = tf.zeros((batch_size,), dtype=tf.int64)
            charge_input = tf.zeros_like(waveform_input)
        elif isinstance(inputs, (list, tuple)):
            if len(inputs) == 3:
                waveform_input, time_input, charge_input = inputs
            elif len(inputs) == 2:
                waveform_input, charge_input = inputs
                batch_size = tf.shape(waveform_input)[0]
                time_input = tf.zeros((batch_size,), dtype=tf.int64)
            else:
                raise ValueError(
                    f"Expected 1, 2, or 3 inputs, got {len(inputs)}"
                )
        else:
            raise TypeError(f"Unsupported input type: {type(inputs)}")
        return self.network([waveform_input, time_input, charge_input])

    # ---- Training ----

    def train_step(self, data: Tuple[tf.Tensor, tf.Tensor]) -> dict:
        """Single training step: noise prediction with MSE loss."""
        images, charges = data
        batch_size = tf.shape(images)[0]
        t = tf.random.uniform(
            minval=0, maxval=self.timesteps, shape=(batch_size,), dtype=tf.int64
        )

        with tf.GradientTape() as tape:
            noise = tf.random.normal(shape=tf.shape(images), dtype=images.dtype)
            images_t = self.gdf_util.q_sample(images, t, noise)
            pred_noise = self.network([images_t, t, charges], training=True)
            loss = tf.reduce_mean(tf.square(noise - pred_noise))

        grads = tape.gradient(loss, self.network.trainable_weights)
        self.optimizer.apply_gradients(
            zip(grads, self.network.trainable_weights)
        )

        # EMA update
        for w, ema_w in zip(self.network.weights, self.ema_network.weights):
            ema_w.assign(self.ema * ema_w + (1.0 - self.ema) * w)

        self.loss_metric.update_state(loss)
        return {"loss": self.loss_metric.result()}

    def test_step(self, data: Tuple[tf.Tensor, tf.Tensor]) -> dict:
        """Single validation step."""
        images, charges = data
        batch_size = tf.shape(images)[0]
        t = tf.random.uniform(
            minval=0, maxval=self.timesteps, shape=(batch_size,), dtype=tf.int64
        )

        noise = tf.random.normal(shape=tf.shape(images), dtype=images.dtype)
        images_t = self.gdf_util.q_sample(images, t, noise)
        pred_noise = self.network([images_t, t, charges], training=False)
        loss = tf.reduce_mean(tf.square(noise - pred_noise))

        self.loss_metric.update_state(loss)
        return {"loss": self.loss_metric.result()}

    @property
    def metrics(self) -> List[keras.metrics.Metric]:
        return [self.loss_metric]

    # ---- Inference: conditional generation ----

    def generate_images(
        self,
        num_images: int,
        charge: np.ndarray,
        waveform_length: int,
        waveform_channels: int = 1,
    ) -> tf.Tensor:
        """Generate waveforms via reverse diffusion.

        Starts from pure Gaussian noise and iteratively denoises over
        ``self.timesteps`` steps, conditioned on ``charge``.

        Parameters
        ----------
        num_images:
            Number of waveforms to generate.
        charge:
            Conditioning array of shape ``(num_images, waveform_length, 1)``.
        waveform_length:
            Length of each waveform in samples.
        waveform_channels:
            Number of waveform channels (default 1).

        Returns
        -------
        tf.Tensor
            Generated waveforms of shape ``(num_images, waveform_length, 1)``.
        """
        samples = tf.random.normal(
            shape=(num_images, waveform_length, waveform_channels),
            dtype=tf.float32,
        )
        for t in reversed(range(self.timesteps)):
            tt = tf.cast(tf.fill([num_images], t), dtype=tf.int64)
            pred_noise = self.ema_network.predict(
                [samples, tt, charge], verbose=0, batch_size=num_images
            )
            samples = self.gdf_util.p_sample(
                pred_noise, samples, tt, clip_denoised=True
            )
        return samples


# ===========================================================================
# Utility
# ===========================================================================

def parse_list_arg(
    arg: Optional[str],
    expected_type: type = int,
    default: Optional[List] = None,
) -> Optional[List]:
    """Parse a comma-separated CLI string into a typed list.

    Parameters
    ----------
    arg:
        Comma-separated string, e.g. ``"64,128,256,512"``.
    expected_type:
        Target type for each element (``int``, ``float``, or ``bool``).
    default:
        Value returned when ``arg`` is ``None``.

    Returns
    -------
    list or None
    """
    if arg is None:
        return default
    if isinstance(arg, str):
        items = [item.strip() for item in arg.split(",")]
        if expected_type == bool:
            return [item.lower() == "true" for item in items]
        return [expected_type(item) for item in items]
    return arg
