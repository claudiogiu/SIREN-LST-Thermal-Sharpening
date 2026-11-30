import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


class BlockAggregator:
    """
    Interface for moving fields between the fine grid and coarser grids by
    exact block averaging, the observation operator assumed by the additivity
    hypothesis of temperature disaggregation, so that degradation, consistency
    checks, and evaluation share one definition of a coarse pixel.

    Attributes:
        minimum_valid_share (float): Share of valid fine pixels required for a coarse pixel to be valid.

    Methods:
        aggregate(values: np.ndarray, valid: np.ndarray, block: int) -> Tuple[np.ndarray, np.ndarray]:
            Returns the block means over the valid fine pixels and the validity of every block.

        expand(values: np.ndarray, block: int) -> np.ndarray:
            Returns the coarse field replicated on the fine grid.
    """

    def __init__(self, minimum_valid_share: float) -> None:
        if not 0.0 < minimum_valid_share <= 1.0:
            raise ValueError("The minimum valid share must lie in the interval from zero excluded to one included.")
        self.minimum_valid_share: float = minimum_valid_share

    def aggregate(self, values: np.ndarray, valid: np.ndarray, block: int) -> Tuple[np.ndarray, np.ndarray]:
        rows, columns = values.shape
        if rows % block != 0 or columns % block != 0:
            raise ValueError(f"The field shape {values.shape} is not divisible by the block size {block}.")
        shape = (rows // block, block, columns // block, block)
        weights = valid.astype(np.float64).reshape(shape)
        sums = np.where(valid, values, 0.0).astype(np.float64).reshape(shape).sum(axis=(1, 3))
        counts = weights.sum(axis=(1, 3))
        coarse_valid = counts >= self.minimum_valid_share * block * block
        means = np.full(counts.shape, np.nan)
        means[coarse_valid] = sums[coarse_valid] / counts[coarse_valid]
        logger.debug(f"Block aggregation completed. Block: {block}. Valid blocks: {int(coarse_valid.sum())}.")
        return means, coarse_valid

    def expand(self, values: np.ndarray, block: int) -> np.ndarray:
        return np.repeat(np.repeat(values, block, axis=0), block, axis=1)
