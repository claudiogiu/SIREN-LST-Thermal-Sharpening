import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as transform_coordinates
from rasterio.windows import Window

from src.config.constants import RAW_DIR
from src.config.study_config import SourceConfig

logger = logging.getLogger(__name__)

_GEOGRAPHIC_CRS: str = "EPSG:4326"


class StacService:
    """
    Interface for querying the open Microsoft Planetary Computer catalogue
    and reading windows of its Cloud Optimized GeoTIFF assets through
    anonymous shared access signatures, with a local cache of the item
    documents, so that only the pixels of the study area are transferred.

    Attributes:
        config (SourceConfig): Location of the catalogue and network parameters.
        cache_dir (Path): Folder holding the cached item documents.
        _session (requests.Session): Persistent HTTP session.
        _tokens (Dict[str, str]): Shared access signatures already obtained, keyed by collection.

    Methods:
        _cache_path(collection: str, item_id: str) -> Path:
            Returns the cache file of an item document.

        item(collection: str, item_id: str) -> Dict[str, Any]:
            Returns the STAC document of an item, from cache when available.

        signed_href(collection: str, href: str) -> str:
            Returns the asset address extended with an anonymous shared access signature.

        read_window(href: str, latitude: float, longitude: float, size: int) -> Tuple[np.ndarray, Affine, str]:
            Returns the square window of an asset centered on a geographic point, its transform, and its reference system.

        read_reprojected(href: str, crs: str, grid_transform: Affine, shape: Tuple[int, int]) -> np.ndarray:
            Returns a categorical asset resampled by majority on the supplied grid.
    """

    def __init__(self, config: SourceConfig, cache_dir: Optional[Path] = None) -> None:
        resolved_dir = cache_dir or (RAW_DIR / "stac")
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.config: SourceConfig = config
        self.cache_dir: Path = resolved_dir
        self._session: requests.Session = requests.Session()
        self._tokens: Dict[str, str] = {}
        logger.info("STAC service initialization completed.")

    def _cache_path(self, collection: str, item_id: str) -> Path:
        return self.cache_dir / f"{collection}__{item_id}.json"

    def item(self, collection: str, item_id: str) -> Dict[str, Any]:
        cache_path = self._cache_path(collection, item_id)
        if cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        url = f"{self.config.stac_url}/collections/{collection}/items/{item_id}"
        logger.info(f"Sending GET request to the STAC catalogue. Endpoint: {url}.")
        try:
            response = self._session.get(url, timeout=self.config.timeout_seconds)
            response.raise_for_status()
            document = response.json()
        except (requests.RequestException, ValueError) as e:
            logger.error(f"STAC request failed: {e}")
            raise RuntimeError(f"The STAC catalogue did not return a valid document for the item {item_id}.") from e
        cache_path.write_text(json.dumps(document), encoding="utf-8")
        return document

    def signed_href(self, collection: str, href: str) -> str:
        if collection not in self._tokens:
            url = f"{self.config.token_url}/{collection}"
            try:
                response = self._session.get(url, timeout=self.config.timeout_seconds)
                response.raise_for_status()
                self._tokens[collection] = response.json()["token"]
            except (requests.RequestException, ValueError, KeyError) as e:
                logger.error(f"Shared access signature request failed: {e}")
                raise RuntimeError(f"The token service did not return a valid signature for the collection {collection}.") from e
            logger.info(f"Anonymous shared access signature successfully obtained. Collection: {collection}.")
        return f"{href}?{self._tokens[collection]}"

    def read_window(self, href: str, latitude: float, longitude: float, size: int) -> Tuple[np.ndarray, Affine, str]:
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(href) as source:
                eastings, northings = transform_coordinates(_GEOGRAPHIC_CRS, source.crs, [longitude], [latitude])
                row, column = source.index(eastings[0], northings[0])
                window = Window(column - size // 2, row - size // 2, size, size)
                values = source.read(1, window=window)
                window_transform = source.window_transform(window)
                crs = source.crs.to_string()
        except RasterioError as e:
            logger.error(f"Asset window read failed: {e}")
            raise RuntimeError("The asset window could not be read from the catalogue.") from e
        if values.shape != (size, size):
            raise RuntimeError(f"The asset window has shape {values.shape} instead of the requested square of side {size}.")
        return values, window_transform, crs

    def read_reprojected(self, href: str, crs: str, grid_transform: Affine, shape: Tuple[int, int]) -> np.ndarray:
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(href) as source:
                with WarpedVRT(source, crs=crs, transform=grid_transform, width=shape[1], height=shape[0], resampling=Resampling.mode) as virtual:
                    values = virtual.read(1)
        except RasterioError as e:
            logger.error(f"Asset reprojection failed: {e}")
            raise RuntimeError("The asset could not be reprojected on the study grid.") from e
        return values
