import logging
from typing import Tuple

import numpy as np

from src.config.study_config import SceneConfig
from src.domain.entities import CovariateName
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem, ThermalScene

logger = logging.getLogger(__name__)


class ProblemBuilder:
    """
    Interface for applying the Wald protocol to a single scene: the reference
    is the temperature at the native thermal resolution, and the coarse input
    of every experiment is its block average, so that reference and input
    share acquisition time, geometry, and retrieval algorithm by construction.

    Attributes:
        config (SceneConfig): Extent and quality screening of the scene.
        aggregator (BlockAggregator): Observation operator shared by degradation and evaluation.

    Methods:
        reference(scene: ThermalScene) -> Tuple[np.ndarray, np.ndarray]:
            Returns the reference temperature and its validity at the native thermal resolution.

        build(scene: ThermalScene, scale_factor: int) -> DownscalingProblem:
            Returns the downscaling problem obtained by degrading the reference by the supplied factor.
    """

    def __init__(self, config: SceneConfig, aggregator: BlockAggregator) -> None:
        self.config: SceneConfig = config
        self.aggregator: BlockAggregator = aggregator
        logger.info("Problem builder initialization completed.")

    def reference(self, scene: ThermalScene) -> Tuple[np.ndarray, np.ndarray]:
        return self.aggregator.aggregate(scene.temperature, scene.valid, self.config.reference_block)

    def build(self, scene: ThermalScene, scale_factor: int) -> DownscalingProblem:
        block = self.config.reference_block * scale_factor
        logger.info(f"Starting construction of the downscaling problem. Scale factor: {scale_factor}. Coarse resolution: {block * scene.resolution_m:.0f} metres.")
        coarse_temperature, coarse_valid = self.aggregator.aggregate(scene.temperature, scene.valid, block)
        covariates = np.stack([scene.covariates[name] for name in CovariateName]).astype(np.float32)
        problem = DownscalingProblem(
            scale_factor=scale_factor,
            block=block,
            coarse_temperature=coarse_temperature,
            coarse_valid=coarse_valid,
            covariates=covariates,
            fine_resolution_m=scene.resolution_m,
        )
        logger.info(f"Downscaling problem successfully built. Coarse pixels: {coarse_valid.size}. Valid coarse pixels: {int(coarse_valid.sum())}.")
        return problem
