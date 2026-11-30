from typing import Any, Tuple, Type

from src.modeling.bicubic_downscaler import BicubicDownscaler
from src.modeling.siren_downscaler import SirenDownscaler
from src.modeling.siren_squared_downscaler import SirenSquaredDownscaler
from src.modeling.tsharp_downscaler import TsharpDownscaler

REGISTERED_DOWNSCALERS: Tuple[Type[Any], ...] = (BicubicDownscaler, TsharpDownscaler, SirenDownscaler, SirenSquaredDownscaler)
