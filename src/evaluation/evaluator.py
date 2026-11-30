import logging
from typing import Dict, Tuple

import numpy as np

from src.config.study_config import EvaluationConfig
from src.domain.entities import MetricField
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem, ThermalScene

logger = logging.getLogger(__name__)


class DownscalingEvaluator:
    """
    Interface for scoring a reconstructed field under the two properties of
    the Wald protocol: synthesis, measured against the reference at the
    native thermal resolution, and consistency, measured against the coarse
    input after re-aggregation, complemented by the effective resolution
    obtained from the Fourier ring correlation with the reference and by the
    urban heat island indicators that matter to a practitioner.

    Attributes:
        config (EvaluationConfig): Land cover classes and thresholds of the heat island indicators.
        aggregator (BlockAggregator): Observation operator of the study.
        reference_block (int): Number of fine pixels along the side of a reference pixel.

    Methods:
        _class_mask(scene: ThermalScene, classes: Tuple[int, ...]) -> np.ndarray:
            Returns the reference pixels dominated by the supplied land cover classes.

        _heat_island_intensity(field: np.ndarray, valid: np.ndarray, scene: ThermalScene) -> float:
            Returns the mean temperature of built-up pixels minus the mean temperature of vegetated pixels.

        _hotspots(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
            Returns the mask of the hottest share of the valid pixels.

        _effective_resolution(prediction: np.ndarray, reference: np.ndarray, valid: np.ndarray, resolution_m: float) -> float:
            Returns the finest spatial period, in metres, at which the Fourier ring correlation with the reference stays above the threshold.

        to_reference(field: np.ndarray) -> np.ndarray:
            Returns a fine field averaged on the reference grid.

        evaluate(field: np.ndarray, scene: ThermalScene, problem: DownscalingProblem, reference: np.ndarray, reference_valid: np.ndarray) -> Dict[str, float]:
            Returns the synthesis, consistency, and heat island metrics of a reconstructed field.
    """

    def __init__(self, config: EvaluationConfig, aggregator: BlockAggregator, reference_block: int) -> None:
        self.config: EvaluationConfig = config
        self.aggregator: BlockAggregator = aggregator
        self.reference_block: int = reference_block
        logger.info("Downscaling evaluator initialization completed.")

    def _class_mask(self, scene: ThermalScene, classes: Tuple[int, ...]) -> np.ndarray:
        members = np.isin(scene.land_cover, classes).astype(np.float64)
        share, _ = self.aggregator.aggregate(members, np.ones(members.shape, dtype=bool), self.reference_block)
        return share >= self.config.class_share

    def _heat_island_intensity(self, field: np.ndarray, valid: np.ndarray, scene: ThermalScene) -> float:
        built_up = self._class_mask(scene, tuple(self.config.built_up_classes)) & valid
        vegetated = self._class_mask(scene, tuple(self.config.vegetated_classes)) & valid
        return float(field[built_up].mean() - field[vegetated].mean())

    def _hotspots(self, field: np.ndarray, valid: np.ndarray) -> np.ndarray:
        threshold = np.quantile(field[valid], 1.0 - self.config.hotspot_share)
        return valid & (field >= threshold)

    def _effective_resolution(self, prediction: np.ndarray, reference: np.ndarray, valid: np.ndarray, resolution_m: float) -> float:
        size = reference.shape[0]
        window = np.outer(np.hanning(size), np.hanning(size))
        spectra = []
        for field in (reference, prediction):
            centered = np.where(valid, field - field[valid].mean(), 0.0) * window
            spectra.append(np.fft.fftshift(np.fft.fft2(centered)))
        rows, columns = np.indices(reference.shape) - size // 2
        rings = np.rint(np.hypot(rows, columns)).astype(int).ravel()
        cross = np.bincount(rings, (spectra[0] * np.conj(spectra[1])).real.ravel())
        reference_power = np.bincount(rings, (np.abs(spectra[0]) ** 2).ravel())
        prediction_power = np.bincount(rings, (np.abs(spectra[1]) ** 2).ravel())
        frequencies = np.arange(1, size // 2 + 1)
        coherence = cross[frequencies] / np.sqrt(reference_power[frequencies] * prediction_power[frequencies])
        periods = size * resolution_m / frequencies
        below = np.nonzero(coherence < self.config.coherence_threshold)[0]
        if len(below) == 0:
            return float(periods[-1])
        index = below[0]
        if index == 0:
            return float(periods[0])
        share = (coherence[index - 1] - self.config.coherence_threshold) / (coherence[index - 1] - coherence[index])
        return float(periods[index - 1] + share * (periods[index] - periods[index - 1]))

    def to_reference(self, field: np.ndarray) -> np.ndarray:
        return self.aggregator.aggregate(field, np.ones(field.shape, dtype=bool), self.reference_block)[0]

    def evaluate(self, field: np.ndarray, scene: ThermalScene, problem: DownscalingProblem, reference: np.ndarray, reference_valid: np.ndarray) -> Dict[str, float]:
        logger.info(f"Starting evaluation of the reconstructed field. Scale factor: {problem.scale_factor}.")
        prediction = self.to_reference(field)
        relative_factor = problem.block // self.reference_block
        coarse_on_reference = self.aggregator.expand(problem.coarse_temperature, relative_factor)
        valid = reference_valid & np.isfinite(coarse_on_reference)
        error = prediction[valid] - reference[valid]
        reference_detail = (reference - coarse_on_reference)[valid]
        prediction_detail = (prediction - coarse_on_reference)[valid]
        detail_correlation = float(np.corrcoef(reference_detail, prediction_detail)[0, 1]) if np.std(prediction_detail) > 0.0 else 0.0
        reaggregated, _ = self.aggregator.aggregate(prediction, np.ones(prediction.shape, dtype=bool), relative_factor)
        consistency = reaggregated[problem.coarse_valid] - problem.coarse_temperature[problem.coarse_valid]
        reference_hotspots = self._hotspots(reference, valid)
        prediction_hotspots = self._hotspots(prediction, valid)
        metrics = {
            MetricField.RMSE.value: float(np.sqrt(np.mean(error ** 2))),
            MetricField.MAE.value: float(np.mean(np.abs(error))),
            MetricField.BIAS.value: float(np.mean(error)),
            MetricField.CORRELATION.value: float(np.corrcoef(reference[valid], prediction[valid])[0, 1]),
            MetricField.DETAIL_CORRELATION.value: detail_correlation,
            MetricField.CONSISTENCY_RMSE.value: float(np.sqrt(np.mean(consistency ** 2))),
            MetricField.HEAT_ISLAND_ERROR.value: self._heat_island_intensity(prediction, valid, scene) - self._heat_island_intensity(reference, valid, scene),
            MetricField.HOTSPOT_IOU.value: float((reference_hotspots & prediction_hotspots).sum() / (reference_hotspots | prediction_hotspots).sum()),
            MetricField.EFFECTIVE_RESOLUTION_M.value: self._effective_resolution(prediction, reference, valid, problem.fine_resolution_m * self.reference_block),
        }
        logger.info(
            f"Reconstructed field successfully evaluated. "
            f"RMSE: {metrics[MetricField.RMSE.value]:.3f} degrees Celsius. "
            f"Detail correlation: {metrics[MetricField.DETAIL_CORRELATION.value]:.3f}. "
            f"Consistency RMSE: {metrics[MetricField.CONSISTENCY_RMSE.value]:.3f} degrees Celsius. "
            f"Hotspot IoU: {metrics[MetricField.HOTSPOT_IOU.value]:.3f}. "
            f"Effective resolution: {metrics[MetricField.EFFECTIVE_RESOLUTION_M.value]:.0f} metres. "
        )
        return metrics
