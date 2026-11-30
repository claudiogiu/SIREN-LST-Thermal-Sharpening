import logging
from typing import Callable, ClassVar, Dict, Type

import numpy as np

from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod
from src.domain.ports import Downscaler
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem

logger = logging.getLogger(__name__)


class DownscalerFactory:
    """
    Interface for registering and instantiating the downscaling methods, so
    that the compared methods are chosen by configuration and a new method is
    added as a new registered class without touching its callers.

    Attributes:
        _registry (Dict[DownscalingMethod, Type[Downscaler[DownscalingProblem, np.ndarray]]]): Mapping between methods and their implementations.

    Methods:
        register(method: DownscalingMethod) -> Callable[[Type[Downscaler[DownscalingProblem, np.ndarray]]], Type[Downscaler[DownscalingProblem, np.ndarray]]]:
            Returns a class decorator that binds the decorated implementation to the supplied method.

        create(method: DownscalingMethod, config: StudyConfig, aggregator: BlockAggregator) -> Downscaler[DownscalingProblem, np.ndarray]:
            Instantiates the implementation registered for the supplied method.
    """

    _registry: ClassVar[Dict[DownscalingMethod, Type[Downscaler[DownscalingProblem, np.ndarray]]]] = {}

    @classmethod
    def register(cls, method: DownscalingMethod) -> Callable[[Type[Downscaler[DownscalingProblem, np.ndarray]]], Type[Downscaler[DownscalingProblem, np.ndarray]]]:
        def decorator(implementation: Type[Downscaler[DownscalingProblem, np.ndarray]]) -> Type[Downscaler[DownscalingProblem, np.ndarray]]:
            cls._registry[method] = implementation
            return implementation
        return decorator

    @classmethod
    def create(cls, method: DownscalingMethod, config: StudyConfig, aggregator: BlockAggregator) -> Downscaler[DownscalingProblem, np.ndarray]:
        if method not in cls._registry:
            raise ValueError(f"No downscaler is registered for the method {method.value}.")
        logger.info(f"Downscaler factory selected the {method.value} implementation.")
        return cls._registry[method](config, aggregator)
