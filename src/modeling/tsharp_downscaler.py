import logging

import numpy as np

from src.config.study_config import StudyConfig
from src.domain.entities import CovariateName, DownscalingMethod
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem
from src.modeling.factory import DownscalerFactory

logger = logging.getLogger(__name__)


@DownscalerFactory.register(DownscalingMethod.TSHARP)
class TsharpDownscaler:
    """
    Interface for the reference statistical method of thermal sharpening
    (TsHARP, Agam et al., 2007): a regression of the coarse temperature on
    the fractional vegetation cover, extended with the built-up index so that
    it receives the same covariates as the neural fields, applied on the fine
    grid and corrected by the coarse residuals so that the coarse means are
    preserved.

    Attributes:
        method (DownscalingMethod): Method implemented by the downscaler.
        config (StudyConfig): Configuration of the study.
        aggregator (BlockAggregator): Observation operator of the study.

    Methods:
        _predictors(problem: DownscalingProblem) -> np.ndarray:
            Returns the fine design matrix built from fractional vegetation cover and built-up index.

        downscale(problem: DownscalingProblem) -> np.ndarray:
            Returns the sharpened temperature on the fine grid.
    """

    method: DownscalingMethod = DownscalingMethod.TSHARP

    def __init__(self, config: StudyConfig, aggregator: BlockAggregator) -> None:
        self.config: StudyConfig = config
        self.aggregator: BlockAggregator = aggregator
        logger.info("TsHARP downscaler initialization completed.")

    def _predictors(self, problem: DownscalingProblem) -> np.ndarray:
        names = list(CovariateName)
        ndvi = problem.covariates[names.index(CovariateName.NDVI)].astype(np.float64)
        ndbi = problem.covariates[names.index(CovariateName.NDBI)].astype(np.float64)
        settings = self.config.tsharp
        ndvi_minimum, ndvi_maximum = np.quantile(ndvi, [settings.lower_quantile, settings.upper_quantile])
        scaled = np.clip((ndvi_maximum - ndvi) / (ndvi_maximum - ndvi_minimum), 0.0, 1.0)
        cover = 1.0 - scaled ** settings.cover_exponent
        return np.stack([np.ones_like(cover), cover, ndbi])

    def downscale(self, problem: DownscalingProblem) -> np.ndarray:
        logger.info(f"Starting TsHARP sharpening. Scale factor: {problem.scale_factor}.")
        fine_predictors = self._predictors(problem)
        everywhere = np.ones(fine_predictors.shape[1:], dtype=bool)
        coarse_predictors = np.stack([self.aggregator.aggregate(layer, everywhere, problem.block)[0] for layer in fine_predictors])
        valid = problem.coarse_valid
        design = coarse_predictors[:, valid].T
        coefficients, _, _, _ = np.linalg.lstsq(design, problem.coarse_temperature[valid], rcond=None)
        coarse_prediction = np.tensordot(coefficients, coarse_predictors, axes=1)
        residual = np.where(valid, problem.coarse_temperature - coarse_prediction, 0.0)
        field = np.tensordot(coefficients, fine_predictors, axes=1) + self.aggregator.expand(residual, problem.block)
        logger.info(
            f"TsHARP sharpening successfully completed. "
            f"Cover coefficient: {coefficients[1]:.3f}. "
            f"Built-up coefficient: {coefficients[2]:.3f}. "
        )
        return field
