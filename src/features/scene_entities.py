from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class RawScene:
    """
    Interface for the digital numbers of the Landsat assets and of the land
    cover map read on the common fine grid, together with their calibration
    and acquisition time, so that the physical conversion happens in one place.

    Attributes:
        bands (MappingProxyType): Digital numbers of every Landsat asset keyed by asset name.
        land_cover (np.ndarray): Land cover classes resampled on the fine grid.
        scales (MappingProxyType): Multiplicative calibration of every Landsat asset.
        offsets (MappingProxyType): Additive calibration of every Landsat asset.
        acquisition (str): Acquisition timestamp of the Landsat scene.

    Methods:
        None.
    """

    bands: MappingProxyType
    land_cover: np.ndarray
    scales: MappingProxyType
    offsets: MappingProxyType
    acquisition: str


@dataclass(frozen=True)
class ThermalScene:
    """
    Interface for the calibrated scene on the fine grid: land surface
    temperature, validity mask, spectral covariates, and land cover, so that
    every experiment starts from the same physical quantities.

    Attributes:
        temperature (np.ndarray): Land surface temperature in degrees Celsius.
        valid (np.ndarray): Mask of the pixels free of clouds, shadows, and fill values.
        covariates (MappingProxyType): Spectral indices keyed by covariate name.
        land_cover (np.ndarray): Land cover classes.
        resolution_m (float): Pixel size in metres.
        acquisition (str): Acquisition timestamp of the Landsat scene.

    Methods:
        None.
    """

    temperature: np.ndarray
    valid: np.ndarray
    covariates: MappingProxyType
    land_cover: np.ndarray
    resolution_m: float
    acquisition: str


@dataclass(frozen=True)
class DownscalingProblem:
    """
    Interface for a single downscaling experiment: the coarse observation
    obtained by block averaging, its validity, and the fine covariates that
    every guided method may use, so that the reference never reaches a method.

    Attributes:
        scale_factor (int): Ratio between the coarse and the reference resolution.
        block (int): Number of fine pixels along the side of a coarse pixel.
        coarse_temperature (np.ndarray): Coarse land surface temperature in degrees Celsius.
        coarse_valid (np.ndarray): Validity mask of the coarse pixels.
        covariates (np.ndarray): Fine covariates stacked along the first axis.
        fine_resolution_m (float): Pixel size of the fine grid in metres.

    Methods:
        None.
    """

    scale_factor: int
    block: int
    coarse_temperature: np.ndarray
    coarse_valid: np.ndarray
    covariates: np.ndarray
    fine_resolution_m: float
