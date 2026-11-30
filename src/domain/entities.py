from enum import Enum


class DownscalingMethod(str, Enum):
    """Enumeration defining the downscaling methods compared by the study."""

    BICUBIC = "BICUBIC"
    TSHARP = "TSHARP"
    SIREN = "SIREN"
    SIREN_SQUARED = "SIREN_SQUARED"


class MetricField(str, Enum):
    """Enumeration defining the column names of the results table."""

    METHOD = "method"
    SCALE_FACTOR = "scale_factor"
    COARSE_RESOLUTION_M = "coarse_resolution_m"
    RMSE = "rmse"
    MAE = "mae"
    BIAS = "bias"
    CORRELATION = "correlation"
    DETAIL_CORRELATION = "detail_correlation"
    CONSISTENCY_RMSE = "consistency_rmse"
    HEAT_ISLAND_ERROR = "heat_island_error"
    HOTSPOT_IOU = "hotspot_iou"
    EFFECTIVE_RESOLUTION_M = "effective_resolution_m"
    RUNTIME_SECONDS = "runtime_seconds"


class CovariateName(str, Enum):
    """Enumeration defining the fine-resolution covariates that guide the downscaling."""

    NDVI = "NDVI"
    NDBI = "NDBI"
