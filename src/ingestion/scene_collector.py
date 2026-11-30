import json
import logging
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Optional

import numpy as np

from src.config.constants import RAW_DIR
from src.config.study_config import SceneConfig, SourceConfig
from src.features.scene_entities import RawScene
from src.services.stac_service import StacService

logger = logging.getLogger(__name__)


class SceneCollector:
    """
    Interface for collecting the pinned Landsat scene and the land cover tile
    on a common fine grid centered on the city, with a local cache of the
    cropped arrays, so that the study area is downloaded once and the
    experiment is reproducible.

    Attributes:
        source_config (SourceConfig): Identifiers of the pinned assets.
        scene_config (SceneConfig): Center and size of the study area.
        service (StacService): Client of the open catalogue.
        cache_dir (Path): Folder holding the cropped arrays.

    Methods:
        _assets() -> Dict[str, str]:
            Returns the Landsat asset names keyed by their role.

        _calibration(document: Dict[str, Any], asset: str) -> Dict[str, float]:
            Returns the scale and offset of an asset declared by the catalogue.

        collect() -> RawScene:
            Returns the raw scene, from cache when available.
    """

    def __init__(self, source_config: SourceConfig, scene_config: SceneConfig, service: StacService, cache_dir: Optional[Path] = None) -> None:
        resolved_dir = cache_dir or (RAW_DIR / "scene")
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.source_config: SourceConfig = source_config
        self.scene_config: SceneConfig = scene_config
        self.service: StacService = service
        self.cache_dir: Path = resolved_dir
        logger.info("Scene collector initialization completed.")

    def _assets(self) -> Dict[str, str]:
        source = self.source_config
        return {
            "temperature": source.temperature_asset,
            "quality": source.quality_asset,
            "red": source.red_asset,
            "near_infrared": source.near_infrared_asset,
            "shortwave_infrared": source.shortwave_infrared_asset,
        }

    def _calibration(self, document: Dict[str, Any], asset: str) -> Dict[str, float]:
        bands = document["assets"][asset].get("raster:bands", [{}])
        return {"scale": float(bands[0].get("scale", 1.0)), "offset": float(bands[0].get("offset", 0.0))}

    def collect(self) -> RawScene:
        source = self.source_config
        scene = self.scene_config
        array_path = self.cache_dir / f"{source.landsat_item}_{scene.fine_pixels}.npz"
        metadata_path = self.cache_dir / f"{source.landsat_item}_{scene.fine_pixels}.json"
        if not (array_path.is_file() and metadata_path.is_file()):
            logger.info(f"Starting collection of the study area. Landsat item: {source.landsat_item}. Side: {scene.fine_pixels} pixels.")
            document = self.service.item(source.landsat_collection, source.landsat_item)
            arrays: Dict[str, np.ndarray] = {}
            calibration: Dict[str, Dict[str, float]] = {}
            grid_transform = None
            crs = ""
            for asset in self._assets().values():
                href = self.service.signed_href(source.landsat_collection, document["assets"][asset]["href"])
                arrays[asset], grid_transform, crs = self.service.read_window(href, scene.center_latitude, scene.center_longitude, scene.fine_pixels)
                calibration[asset] = self._calibration(document, asset)
                logger.info(f"Landsat asset successfully read. Asset: {asset}.")
            land_cover = np.zeros((scene.fine_pixels, scene.fine_pixels), dtype=np.uint8)
            for land_cover_item in source.land_cover_items:
                land_cover_document = self.service.item(source.land_cover_collection, land_cover_item)
                land_cover_href = self.service.signed_href(source.land_cover_collection, land_cover_document["assets"][source.land_cover_asset]["href"])
                tile = self.service.read_reprojected(land_cover_href, crs, grid_transform, (scene.fine_pixels, scene.fine_pixels))
                land_cover = np.where(land_cover == 0, tile, land_cover)
            arrays["land_cover"] = land_cover
            logger.info(f"Land cover tiles successfully resampled on the study grid. Tiles: {len(source.land_cover_items)}. Unclassified share: {(land_cover == 0).mean():.4f}.")
            np.savez_compressed(array_path, **arrays)
            metadata = {
                "calibration": calibration,
                "acquisition": document["properties"]["datetime"],
            }
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with np.load(array_path) as stored:
            arrays = {name: stored[name] for name in stored.files}
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        landsat_assets = list(self._assets().values())
        raw = RawScene(
            bands=MappingProxyType({asset: arrays[asset] for asset in landsat_assets}),
            land_cover=arrays["land_cover"],
            scales=MappingProxyType({asset: metadata["calibration"][asset]["scale"] for asset in landsat_assets}),
            offsets=MappingProxyType({asset: metadata["calibration"][asset]["offset"] for asset in landsat_assets}),
            acquisition=metadata["acquisition"],
        )
        logger.info(f"Raw scene successfully collected. Assets: {len(raw.bands)}. Acquisition: {raw.acquisition}.")
        return raw
