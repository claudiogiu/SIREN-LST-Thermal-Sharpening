import logging

import numpy as np
import torch

from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem
from src.modeling.factory import DownscalerFactory
from src.modeling.siren_downscaler import SirenDownscaler
from src.modeling.siren_network import NeuralTemperatureField
from src.modeling.winner_initializer import WinnerInitializer

logger = logging.getLogger(__name__)

_OUTPUT_CHANNELS: int = 1


@DownscalerFactory.register(DownscalingMethod.SIREN_SQUARED)
class SirenSquaredDownscaler(SirenDownscaler):
    """
    Interface for downscaling with a SIREN² neural field: the same network,
    loss, and schedule as the SIREN downscaler, initialised with the WINNER
    perturbation computed from the spectrum of the coarse observation, so
    that the comparison isolates the effect of the target-aware initialisation.

    Attributes:
        method (DownscalingMethod): Method implemented by the downscaler.
        initializer (WinnerInitializer): Target-aware weight perturbation.
        _block (int): Fine pixels along the side of a coarse pixel, converting the spectral centroid into cycles per fine pixel.

    Methods:
        downscale(problem: DownscalingProblem) -> np.ndarray:
            Records the block size of the problem and delegates the downscaling to the SIREN procedure.

        _initialize(network: NeuralTemperatureField, target: np.ndarray, generator: torch.Generator) -> None:
            Perturbs the first two weight matrices of the spatial SIREN according to the spectral centroid of the target.
    """

    method: DownscalingMethod = DownscalingMethod.SIREN_SQUARED

    def __init__(self, config: StudyConfig, aggregator: BlockAggregator) -> None:
        super().__init__(config, aggregator)
        self.initializer: WinnerInitializer = WinnerInitializer(config.winner)
        self._block: int = 1

    def downscale(self, problem: DownscalingProblem) -> np.ndarray:
        self._block = problem.block
        return super().downscale(problem)

    def _initialize(self, network: NeuralTemperatureField, target: np.ndarray, generator: torch.Generator) -> None:
        centroid = self.initializer.spectral_centroid(target) / self._block
        self.initializer.perturb(network.spatial, centroid, _OUTPUT_CHANNELS, generator)
        self.metadata["spectral_centroid"] = centroid
