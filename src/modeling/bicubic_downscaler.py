import logging

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt

from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem
from src.modeling.factory import DownscalerFactory

logger = logging.getLogger(__name__)

_SPLINE_DEGREE: int = 3


@DownscalerFactory.register(DownscalingMethod.BICUBIC)
class BicubicDownscaler:
    """
    Interface for the traditional baseline: bicubic spline interpolation of
    the coarse temperature through the centers of the coarse pixels, which
    uses no covariate and does not enforce the coarse means, so that the
    added value of the guided methods is measured against standard upscaling.

    Attributes:
        method (DownscalingMethod): Method implemented by the downscaler.
        config (StudyConfig): Configuration of the study.
        aggregator (BlockAggregator): Observation operator of the study.

    Methods:
        _filled(problem: DownscalingProblem) -> np.ndarray:
            Returns the coarse temperature with invalid pixels replaced by their nearest valid neighbour.

        downscale(problem: DownscalingProblem) -> np.ndarray:
            Returns the interpolated temperature on the fine grid.
    """

    method: DownscalingMethod = DownscalingMethod.BICUBIC

    def __init__(self, config: StudyConfig, aggregator: BlockAggregator) -> None:
        self.config: StudyConfig = config
        self.aggregator: BlockAggregator = aggregator
        logger.info("Bicubic downscaler initialization completed.")

    def _filled(self, problem: DownscalingProblem) -> np.ndarray:
        indices = distance_transform_edt(~problem.coarse_valid, return_distances=False, return_indices=True)
        return problem.coarse_temperature[indices[0], indices[1]]

    def downscale(self, problem: DownscalingProblem) -> np.ndarray:
        logger.info(f"Starting bicubic interpolation. Scale factor: {problem.scale_factor}.")
        coarse = self._filled(problem)
        rows, columns = coarse.shape
        fine_rows, fine_columns = rows * problem.block, columns * problem.block
        row_centers = (np.arange(rows) + 0.5) * problem.block - 0.5
        column_centers = (np.arange(columns) + 0.5) * problem.block - 0.5
        spline = RectBivariateSpline(
            row_centers, column_centers, coarse, kx=_SPLINE_DEGREE, ky=_SPLINE_DEGREE,
            bbox=[-0.5, fine_rows - 0.5, -0.5, fine_columns - 0.5],
        )
        field = spline(np.arange(fine_rows), np.arange(fine_columns))
        logger.info(f"Bicubic interpolation successfully completed. Fine shape: {field.shape}.")
        return field
