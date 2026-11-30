from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Tuple

import numpy as np

from src.features.scene_entities import ThermalScene


@dataclass(frozen=True)
class StudyOutcome:
    """
    Interface for everything the report needs from the experiment: the
    metrics of every method and factor and the fields of the figure factor on
    the reference grid, so that rendering never repeats a computation.

    Attributes:
        metrics (Tuple[Dict[str, Any], ...]): One row of metrics per method and scale factor.
        scene (ThermalScene): Calibrated scene on the fine grid.
        reference (np.ndarray): Reference temperature at the native thermal resolution.
        reference_valid (np.ndarray): Validity of the reference pixels.
        coarse (np.ndarray): Coarse input of the figure factor replicated on the reference grid.
        fields (MappingProxyType): Reconstructed fields of the figure factor on the reference grid, keyed by method.

    Methods:
        None.
    """

    metrics: Tuple[Dict[str, Any], ...]
    scene: ThermalScene
    reference: np.ndarray
    reference_valid: np.ndarray
    coarse: np.ndarray
    fields: MappingProxyType
