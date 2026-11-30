import logging
import math
from typing import Tuple

import numpy as np
import torch

from src.config.study_config import WinnerConfig
from src.modeling.siren_network import SirenNetwork

logger = logging.getLogger(__name__)


class WinnerInitializer:
    """
    Interface for the target-aware Weight Initialization with Noise for
    Neural Representations (WINNER, Chandravamsi et al., 2025), which
    perturbs the weights feeding the first two hidden layers of a SIREN with
    Gaussian noise scaled by the spectral centroid of the target, so that the
    frequency support of the network matches the spectrum of the signal.

    Attributes:
        config (WinnerConfig): Noise scale hyperparameters.

    Methods:
        spectral_centroid(target: np.ndarray) -> float:
            Returns twice the amplitude-weighted mean radial frequency of the target, in cycles per sample.

        noise_scales(centroid: float, channels: int) -> Tuple[float, float]:
            Returns the noise scales of the first and second weight matrices.

        perturb(network: SirenNetwork, centroid: float, channels: int, generator: torch.Generator) -> None:
            Adds the Gaussian perturbation to the first two weight matrices of the network.
    """

    def __init__(self, config: WinnerConfig) -> None:
        self.config: WinnerConfig = config
        logger.info("WINNER initializer initialization completed.")

    def spectral_centroid(self, target: np.ndarray) -> float:
        amplitude = np.abs(np.fft.fft2(target))
        row_frequencies = np.fft.fftfreq(target.shape[0])
        column_frequencies = np.fft.fftfreq(target.shape[1])
        radial = np.sqrt(row_frequencies[:, None] ** 2 + column_frequencies[None, :] ** 2)
        return float(2.0 * (radial * amplitude).sum() / amplitude.sum())

    def noise_scales(self, centroid: float, channels: int) -> Tuple[float, float]:
        first = self.config.maximum_first_scale * (1.0 - math.exp(-self.config.first_rate * centroid / channels))
        second = self.config.second_slope * centroid / channels
        return first, second

    def perturb(self, network: SirenNetwork, centroid: float, channels: int, generator: torch.Generator) -> None:
        first, second = self.noise_scales(centroid, channels)
        with torch.no_grad():
            for layer, scale in zip(network.layers[:2], (first, second), strict=True):
                noise = torch.randn(layer.linear.weight.shape, generator=generator) * (scale / network.omega)
                layer.linear.weight.add_(noise)
        logger.info(f"WINNER perturbation successfully applied. Spectral centroid: {centroid:.4f}. First scale: {first:.3f}. Second scale: {second:.3f}.")
