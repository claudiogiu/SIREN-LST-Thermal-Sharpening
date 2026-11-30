from typing import Protocol, TypeVar

from src.domain.entities import DownscalingMethod

ProblemT = TypeVar("ProblemT", contravariant=True)
FieldT = TypeVar("FieldT", covariant=True)


class Downscaler(Protocol[ProblemT, FieldT]):
    """
    Interface for reconstructing a fine-resolution temperature field from a
    coarse observation and fine-resolution covariates, so that every method
    is compared on the same problem and through the same entry point.

    Attributes:
        method (DownscalingMethod): Method implemented by the downscaler.

    Methods:
        downscale(problem: ProblemT) -> FieldT:
            Returns the temperature field reconstructed on the fine grid of the problem.
    """

    method: DownscalingMethod

    def downscale(self, problem: ProblemT) -> FieldT: ...
