import logging
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as functional

from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod
from src.features.block_aggregator import BlockAggregator
from src.features.scene_entities import DownscalingProblem
from src.modeling.factory import DownscalerFactory
from src.modeling.siren_network import NeuralTemperatureField
from src.services.checkpoint_service import CheckpointService

logger = logging.getLogger(__name__)

_LOG_SHARE: float = 0.1


@DownscalerFactory.register(DownscalingMethod.SIREN)
class SirenDownscaler:
    """
    Interface for downscaling with a sinusoidal neural field trained from
    scratch on a single scene: a SIREN of the continuous position represents
    the heat island background and a smooth covariate network adds the land
    surface detail, and the sum is trained only on the coarse observation
    through the block-average operator, so that the coarse means are honoured
    while the sub-pixel structure is inferred from the covariates; the
    trained weights are persisted for later reuse.

    Attributes:
        method (DownscalingMethod): Method implemented by the downscaler.
        config (StudyConfig): Configuration of the study.
        aggregator (BlockAggregator): Observation operator of the study.
        checkpoints (CheckpointService): Store of the trained weights.
        network (Optional[NeuralTemperatureField]): Trained network, available after downscaling.
        metadata (Dict[str, Any]): Normalisation statistics and training record of the trained network.

    Methods:
        _checkpoint_name(problem: DownscalingProblem) -> str:
            Returns the file name of the checkpoint of the problem.

        _covariate_bounds(problem: DownscalingProblem) -> np.ndarray:
            Returns the lower and upper quantiles used to scale every covariate.

        _covariate_grid(problem: DownscalingProblem) -> torch.Tensor:
            Returns the covariates scaled to the interval from minus one to one.

        _pixel_inputs(grid: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
            Returns the network inputs at the centers of the supplied fine pixels.

        _build_network(channels: int) -> NeuralTemperatureField:
            Returns a freshly initialised network.

        _initialize(network: NeuralTemperatureField, target: np.ndarray, generator: torch.Generator) -> None:
            Applies any target-aware initialisation, none for the base SIREN.

        _train(problem: DownscalingProblem, grid: torch.Tensor) -> None:
            Trains the network on the coarse observation and persists its weights.

        _restore(problem: DownscalingProblem) -> bool:
            Restores the network from its checkpoint and returns whether it was found.

        _predict(grid: torch.Tensor) -> np.ndarray:
            Returns the standardised network output at the center of every fine pixel.

        downscale(problem: DownscalingProblem) -> np.ndarray:
            Returns the temperature field on the fine grid, training the network only when no checkpoint exists.
    """

    method: DownscalingMethod = DownscalingMethod.SIREN

    def __init__(self, config: StudyConfig, aggregator: BlockAggregator) -> None:
        self.config: StudyConfig = config
        self.aggregator: BlockAggregator = aggregator
        self.checkpoints: CheckpointService = CheckpointService()
        self.network: Optional[NeuralTemperatureField] = None
        self.metadata: Dict[str, Any] = {}
        torch.set_num_threads(config.siren.threads)
        logger.info(f"{self.method.value} downscaler initialization completed.")

    def _checkpoint_name(self, problem: DownscalingProblem) -> str:
        return f"{self.method.value.lower()}_{self.config.scene.name.lower()}_x{problem.scale_factor}{self.config.siren.checkpoint_suffix}"

    def _covariate_bounds(self, problem: DownscalingProblem) -> np.ndarray:
        settings = self.config.siren
        flattened = problem.covariates.reshape(problem.covariates.shape[0], -1)
        return np.quantile(flattened, [settings.covariate_lower_quantile, settings.covariate_upper_quantile], axis=1).T

    def _covariate_grid(self, problem: DownscalingProblem) -> torch.Tensor:
        bounds = np.asarray(self.metadata["covariate_bounds"])
        lower, upper = bounds[:, 0][:, None, None], bounds[:, 1][:, None, None]
        scaled = np.clip(2.0 * (problem.covariates - lower) / (upper - lower) - 1.0, -1.0, 1.0)
        return torch.as_tensor(scaled, dtype=torch.float32).unsqueeze(0)

    def _pixel_inputs(self, grid: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
        height, width = grid.shape[-2:]
        x = (2.0 * columns.float() + 1.0) / width - 1.0
        y = (2.0 * rows.float() + 1.0) / height - 1.0
        covariates = grid[0][:, rows, columns].T
        return torch.cat([x[:, None], y[:, None], covariates], dim=1)

    def _build_network(self, channels: int) -> NeuralTemperatureField:
        settings = self.config.siren
        return NeuralTemperatureField(
            channels, settings.hidden_features, settings.hidden_layers, settings.omega,
            settings.covariate_hidden_features, settings.covariate_hidden_layers,
        )

    def _initialize(self, network: NeuralTemperatureField, target: np.ndarray, generator: torch.Generator) -> None:
        return None

    def _train(self, problem: DownscalingProblem, grid: torch.Tensor) -> None:
        settings = self.config.siren
        generator = torch.Generator().manual_seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        valid = problem.coarse_valid
        mean = float(np.mean(problem.coarse_temperature[valid]))
        deviation = float(np.std(problem.coarse_temperature[valid]))
        standardized = np.where(valid, (problem.coarse_temperature - mean) / deviation, 0.0)
        self.metadata.update({"temperature_mean": mean, "temperature_deviation": deviation})
        network = self._build_network(grid.shape[1])
        self._initialize(network, standardized, generator)
        coarse_rows, coarse_columns = np.nonzero(valid)
        coarse_rows_tensor = torch.as_tensor(coarse_rows)
        coarse_columns_tensor = torch.as_tensor(coarse_columns)
        targets = torch.as_tensor(standardized[coarse_rows, coarse_columns], dtype=torch.float32)
        offsets_row, offsets_column = torch.meshgrid(torch.arange(problem.block), torch.arange(problem.block), indexing="ij")
        offsets_row, offsets_column = offsets_row.reshape(-1), offsets_column.reshape(-1)
        batch_size = max(1, settings.points_per_step // (problem.block * problem.block))
        optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.training_steps, eta_min=settings.minimum_learning_rate)
        log_every = max(1, int(settings.training_steps * _LOG_SHARE))
        logger.info(
            f"Starting training of the {self.method.value} network. "
            f"Scale factor: {problem.scale_factor}. "
            f"Coarse pixels: {len(targets)}. "
            f"Coarse pixels per step: {batch_size}. "
            f"Steps: {settings.training_steps}. "
        )
        start = time.time()
        permutation = torch.randperm(len(targets), generator=generator)
        cursor = 0
        loss_value = float("nan")
        for step in range(1, settings.training_steps + 1):
            if cursor + batch_size > len(permutation):
                permutation = torch.randperm(len(targets), generator=generator)
                cursor = 0
            batch = permutation[cursor:cursor + batch_size]
            cursor += batch_size
            rows = (coarse_rows_tensor[batch][:, None] * problem.block + offsets_row[None, :]).reshape(-1)
            columns = (coarse_columns_tensor[batch][:, None] * problem.block + offsets_column[None, :]).reshape(-1)
            prediction = network(self._pixel_inputs(grid, rows, columns)).view(len(batch), -1).mean(dim=1)
            loss = functional.mse_loss(prediction, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_value = float(loss.item())
            if step % log_every == 0:
                logger.info(f"{self.method.value} training progress. Step: {step}. Block-average loss: {loss_value:.6f}. Elapsed: {time.time() - start:.1f} seconds.")
        self.network = network.eval()
        self.metadata.update({"training_seconds": time.time() - start, "final_loss": loss_value})
        self.checkpoints.save(self._checkpoint_name(problem), network.state_dict(), self.metadata)
        logger.info(f"{self.method.value} training successfully completed. Duration: {self.metadata['training_seconds']:.1f} seconds.")

    def _restore(self, problem: DownscalingProblem) -> bool:
        if not self.config.siren.reuse_checkpoints:
            return False
        checkpoint = self.checkpoints.load(self._checkpoint_name(problem))
        if checkpoint is None:
            return False
        network = self._build_network(problem.covariates.shape[0])
        network.load_state_dict(checkpoint["state"])
        self.network = network.eval()
        self.metadata = dict(checkpoint["metadata"])
        return True

    def _predict(self, grid: torch.Tensor) -> np.ndarray:
        height, width = grid.shape[-2:]
        rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        rows, columns = rows.reshape(-1), columns.reshape(-1)
        chunk = self.config.siren.inference_chunk
        outputs = []
        with torch.no_grad():
            for start in range(0, len(rows), chunk):
                outputs.append(self.network(self._pixel_inputs(grid, rows[start:start + chunk], columns[start:start + chunk])))
        return torch.cat(outputs).view(height, width).numpy().astype(np.float64)

    def downscale(self, problem: DownscalingProblem) -> np.ndarray:
        logger.info(f"Starting {self.method.value} downscaling. Scale factor: {problem.scale_factor}.")
        if not self._restore(problem):
            self.metadata = {"covariate_bounds": self._covariate_bounds(problem).tolist()}
            self._train(problem, self._covariate_grid(problem))
        grid = self._covariate_grid(problem)
        field = self._predict(grid) * self.metadata["temperature_deviation"] + self.metadata["temperature_mean"]
        logger.info(f"{self.method.value} downscaling successfully completed. Fine shape: {field.shape}.")
        return field
