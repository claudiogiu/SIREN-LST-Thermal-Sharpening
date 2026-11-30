import logging
import math

import torch
from torch import nn

logger = logging.getLogger(__name__)

_COORDINATE_CHANNELS: int = 2


class SineLayer(nn.Module):
    """
    Interface for a fully connected layer followed by the sinusoidal
    activation of Sitzmann et al. (2020), with the principled uniform
    initialization that keeps the pre-activations distributed across a few
    periods of the sine, so that deep stacks remain trainable.

    Attributes:
        omega (float): Frequency multiplier applied to the pre-activations.
        is_first (bool): Whether the layer receives the network inputs.
        linear (nn.Linear): Affine map of the layer.

    Methods:
        _initialize() -> None:
            Draws the weights from the SIREN uniform distribution.

        forward(inputs: torch.Tensor) -> torch.Tensor:
            Returns the sine of the scaled affine map of the inputs.
    """

    def __init__(self, in_features: int, out_features: int, omega: float, is_first: bool) -> None:
        super().__init__()
        self.omega: float = omega
        self.is_first: bool = is_first
        self.linear: nn.Linear = nn.Linear(in_features, out_features)
        self._initialize()

    def _initialize(self) -> None:
        fan_in = self.linear.in_features
        bound = 1.0 / fan_in if self.is_first else math.sqrt(6.0 / fan_in) / self.omega
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * self.linear(inputs))


class SirenNetwork(nn.Module):
    """
    Interface for a sinusoidal representation network mapping continuous
    planar coordinates to a scalar field, so that a spatial field is
    represented as a differentiable function without a native resolution.

    Attributes:
        omega (float): Frequency multiplier of the sine layers.
        layers (nn.ModuleList): Sine layers of the network.
        output (nn.Linear): Final linear read-out.

    Methods:
        forward(coordinates: torch.Tensor) -> torch.Tensor:
            Returns the field value at every coordinate.
    """

    def __init__(self, hidden_features: int, hidden_layers: int, omega: float) -> None:
        super().__init__()
        self.omega: float = omega
        widths = [_COORDINATE_CHANNELS] + [hidden_features] * (hidden_layers + 1)
        self.layers: nn.ModuleList = nn.ModuleList(
            SineLayer(widths[index], widths[index + 1], omega, is_first=index == 0) for index in range(len(widths) - 1)
        )
        self.output: nn.Linear = nn.Linear(hidden_features, 1)
        bound = math.sqrt(6.0 / hidden_features) / omega
        with torch.no_grad():
            self.output.weight.uniform_(-bound, bound)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        hidden = coordinates
        for layer in self.layers:
            hidden = layer(hidden)
        return self.output(hidden).squeeze(-1)


class CovariateNetwork(nn.Module):
    """
    Interface for a small multilayer perceptron with smooth hyperbolic
    tangent activations mapping the surface covariates of a point to a
    temperature contribution, so that the response to vegetation and built-up
    cover is nonlinear but smooth and does not amplify pixel-level noise.

    Attributes:
        layers (nn.Sequential): Hidden layers and linear read-out.

    Methods:
        forward(covariates: torch.Tensor) -> torch.Tensor:
            Returns the covariate contribution at every point.
    """

    def __init__(self, in_features: int, hidden_features: int, hidden_layers: int) -> None:
        super().__init__()
        modules = []
        width = in_features
        for _ in range(hidden_layers):
            modules.extend([nn.Linear(width, hidden_features), nn.Tanh()])
            width = hidden_features
        modules.append(nn.Linear(width, 1))
        self.layers: nn.Sequential = nn.Sequential(*modules)

    def forward(self, covariates: torch.Tensor) -> torch.Tensor:
        return self.layers(covariates).squeeze(-1)


class NeuralTemperatureField(nn.Module):
    """
    Interface for the additive neural temperature field: a SIREN of the
    position alone, which represents the continuous heat island background,
    plus a smooth covariate network, which adds the land surface detail,
    so that sinusoidal activations act only on coordinates, the inputs for
    which their frequency scale is designed.

    Attributes:
        spatial (SirenNetwork): Continuous background field of the position.
        surface (CovariateNetwork): Contribution of the surface covariates.

    Methods:
        forward(inputs: torch.Tensor) -> torch.Tensor:
            Returns the field at points described by coordinates followed by covariates.
    """

    def __init__(self, covariate_channels: int, hidden_features: int, hidden_layers: int, omega: float, covariate_hidden_features: int, covariate_hidden_layers: int) -> None:
        super().__init__()
        self.spatial: SirenNetwork = SirenNetwork(hidden_features, hidden_layers, omega)
        self.surface: CovariateNetwork = CovariateNetwork(covariate_channels, covariate_hidden_features, covariate_hidden_layers)
        logger.debug(f"Neural temperature field constructed. Parameters: {sum(parameter.numel() for parameter in self.parameters())}.")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.spatial(inputs[:, :_COORDINATE_CHANNELS]) + self.surface(inputs[:, _COORDINATE_CHANNELS:])

