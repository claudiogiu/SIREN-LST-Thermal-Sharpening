import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.config.constants import MODELS_DIR

logger = logging.getLogger(__name__)


class CheckpointService:
    """
    Interface for persisting and restoring the trained weights of the neural
    fields together with the normalisation statistics needed to query them,
    so that the figure and the metrics are regenerated without repeating the training.

    Attributes:
        models_dir (Path): Folder holding the checkpoints.

    Methods:
        path(name: str) -> Path:
            Returns the location of a checkpoint.

        save(name: str, state: Dict[str, torch.Tensor], metadata: Dict[str, Any]) -> Path:
            Writes the weights and their metadata and returns the checkpoint location.

        load(name: str) -> Optional[Dict[str, Any]]:
            Returns the stored weights and metadata, or nothing when the checkpoint is absent.
    """

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        resolved_dir = models_dir or MODELS_DIR
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir: Path = resolved_dir
        logger.info("Checkpoint service initialization completed.")

    def path(self, name: str) -> Path:
        return self.models_dir / name

    def save(self, name: str, state: Dict[str, torch.Tensor], metadata: Dict[str, Any]) -> Path:
        path = self.path(name)
        logger.info(f"Starting persistence of the network weights. File: {name}.")
        torch.save({"state": state, "metadata": metadata}, path)
        logger.info(f"Network weights successfully persisted. File: {name}.")
        return path

    def load(self, name: str) -> Optional[Dict[str, Any]]:
        path = self.path(name)
        if not path.is_file():
            return None
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError) as e:
            logger.error(f"Checkpoint loading failed: {e}")
            raise RuntimeError(f"The checkpoint {name} could not be restored.") from e
        logger.info(f"Network weights successfully restored. File: {name}.")
        return checkpoint
