import logging
from types import MappingProxyType

import numpy as np

from src.config.study_config import SceneConfig, SourceConfig
from src.domain.entities import CovariateName
from src.features.scene_entities import RawScene, ThermalScene

logger = logging.getLogger(__name__)


class SceneBuilder:
    """
    Interface for converting the digital numbers of the Landsat Collection 2
    Level-2 assets into land surface temperature, a quality mask, and the
    vegetation and built-up indices, so that every downstream component works
    with physical quantities.

    Attributes:
        scene_config (SceneConfig): Extent and quality screening of the scene.
        source_config (SourceConfig): Names of the Landsat assets.

    Methods:
        _calibrate(raw: RawScene, asset: str) -> np.ndarray:
            Returns the calibrated values of an asset, with fill values set to not-a-number.

        _quality_mask(raw: RawScene) -> np.ndarray:
            Returns the mask of the pixels whose quality bits flag no fill, cloud, cirrus, or shadow.

        _normalized_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
            Returns the normalized difference of two reflectance fields.

        build(raw: RawScene) -> ThermalScene:
            Returns the calibrated scene.
    """

    def __init__(self, scene_config: SceneConfig, source_config: SourceConfig) -> None:
        self.scene_config: SceneConfig = scene_config
        self.source_config: SourceConfig = source_config
        logger.info("Scene builder initialization completed.")

    def _calibrate(self, raw: RawScene, asset: str) -> np.ndarray:
        digital_numbers = raw.bands[asset]
        values = digital_numbers.astype(np.float64) * raw.scales[asset] + raw.offsets[asset]
        return np.where(digital_numbers == 0, np.nan, values)

    def _quality_mask(self, raw: RawScene) -> np.ndarray:
        quality = raw.bands[self.source_config.quality_asset].astype(np.uint32)
        flagged = np.zeros(quality.shape, dtype=bool)
        for bit in self.scene_config.quality_masked_bits:
            flagged |= (quality >> bit) & 1 == 1
        return ~flagged

    def _normalized_difference(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        denominator = first + second
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(denominator) > 0.0, (first - second) / denominator, np.nan)

    def build(self, raw: RawScene) -> ThermalScene:
        logger.info("Starting calibration of the Landsat scene.")
        source = self.source_config
        temperature = self._calibrate(raw, source.temperature_asset) - self.scene_config.kelvin_offset
        red = self._calibrate(raw, source.red_asset)
        near_infrared = self._calibrate(raw, source.near_infrared_asset)
        shortwave_infrared = self._calibrate(raw, source.shortwave_infrared_asset)
        ndvi = self._normalized_difference(near_infrared, red)
        ndbi = self._normalized_difference(shortwave_infrared, near_infrared)
        valid = self._quality_mask(raw) & np.isfinite(temperature) & np.isfinite(ndvi) & np.isfinite(ndbi)
        scene = ThermalScene(
            temperature=temperature,
            valid=valid,
            covariates=MappingProxyType({CovariateName.NDVI: np.nan_to_num(ndvi), CovariateName.NDBI: np.nan_to_num(ndbi)}),
            land_cover=raw.land_cover,
            resolution_m=self.scene_config.fine_resolution_m,
            acquisition=raw.acquisition,
        )
        logger.info(
            f"Landsat scene successfully calibrated. "
            f"Valid share: {valid.mean():.4f}. "
            f"Temperature range: {np.nanmin(temperature[valid]):.2f} to {np.nanmax(temperature[valid]):.2f} degrees Celsius. "
        )
        return scene
