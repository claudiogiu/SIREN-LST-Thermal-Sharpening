import csv
import logging
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Optional

import numpy as np

from src.config.constants import PROCESSED_DIR
from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod, MetricField
from src.evaluation.evaluator import DownscalingEvaluator
from src.evaluation.result_entities import StudyOutcome
from src.features.block_aggregator import BlockAggregator
from src.features.problem_builder import ProblemBuilder
from src.features.scene_builder import SceneBuilder
from src.ingestion.scene_collector import SceneCollector
from src.modeling.factory import DownscalerFactory
from src.modeling.registry import REGISTERED_DOWNSCALERS
from src.modeling.siren_downscaler import SirenDownscaler
from src.services.stac_service import StacService

logger = logging.getLogger(__name__)


class ExperimentPipeline:
    """
    Interface for executing the downscaling experiment on the pinned scene:
    collection of the open data, construction of the reference and of the
    degraded inputs, reconstruction with every method at every factor, and
    evaluation, so that the report receives a complete and reproducible outcome.

    Attributes:
        config (StudyConfig): Configuration of the study.
        processed_dir (Path): Folder receiving the results table.
        aggregator (BlockAggregator): Observation operator shared by degradation and evaluation.

    Methods:
        _runtime(downscaler: Any, elapsed: float) -> float:
            Returns the training time recorded by a neural field, or the measured duration of any other method.

        _export(rows: List[Dict[str, Any]]) -> Path:
            Writes the results table and returns its location.

        run() -> StudyOutcome:
            Executes the experiment and returns its outcome.
    """

    def __init__(self, config: StudyConfig, processed_dir: Optional[Path] = None) -> None:
        resolved_dir = processed_dir or PROCESSED_DIR
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.config: StudyConfig = config
        self.processed_dir: Path = resolved_dir
        self.aggregator: BlockAggregator = BlockAggregator(config.scene.minimum_valid_share)
        logger.info(f"Experiment pipeline initialization completed. Registered downscalers: {len(REGISTERED_DOWNSCALERS)}.")

    def _runtime(self, downscaler: Any, elapsed: float) -> float:
        if isinstance(downscaler, SirenDownscaler):
            return float(downscaler.metadata.get("training_seconds", elapsed))
        return elapsed

    def _export(self, rows: List[Dict[str, Any]]) -> Path:
        path = self.processed_dir / self.config.report.results_name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[field.value for field in MetricField])
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Results table successfully exported. File: {path.name}. Rows: {len(rows)}.")
        return path

    def run(self) -> StudyOutcome:
        logger.info("Starting the downscaling experiment.")
        config = self.config
        raw = SceneCollector(config.source, config.scene, StacService(config.source)).collect()
        scene = SceneBuilder(config.scene, config.source).build(raw)
        problems = ProblemBuilder(config.scene, self.aggregator)
        reference, reference_valid = problems.reference(scene)
        evaluator = DownscalingEvaluator(config.evaluation, self.aggregator, config.scene.reference_block)
        rows: List[Dict[str, Any]] = []
        fields: Dict[DownscalingMethod, np.ndarray] = {}
        coarse = np.empty(0)
        for scale_factor in config.experiment.scale_factors:
            problem = problems.build(scene, scale_factor)
            for method_name in config.experiment.methods:
                method = DownscalingMethod(method_name)
                downscaler = DownscalerFactory.create(method, config, self.aggregator)
                start = time.time()
                field = downscaler.downscale(problem)
                elapsed = time.time() - start
                metrics = evaluator.evaluate(field, scene, problem, reference, reference_valid)
                rows.append({
                    MetricField.METHOD.value: method.value,
                    MetricField.SCALE_FACTOR.value: scale_factor,
                    MetricField.COARSE_RESOLUTION_M.value: problem.block * problem.fine_resolution_m,
                    **metrics,
                    MetricField.RUNTIME_SECONDS.value: self._runtime(downscaler, elapsed),
                })
                if scale_factor == config.report.figure_scale_factor:
                    fields[method] = evaluator.to_reference(field)
            if scale_factor == config.report.figure_scale_factor:
                coarse = self.aggregator.expand(problem.coarse_temperature, problem.block // config.scene.reference_block)
        self._export(rows)
        logger.info(f"Downscaling experiment successfully completed. Evaluated configurations: {len(rows)}.")
        return StudyOutcome(
            metrics=tuple(rows),
            scene=scene,
            reference=reference,
            reference_valid=reference_valid,
            coarse=coarse,
            fields=MappingProxyType(fields),
        )
