import logging
from pathlib import Path
from typing import Optional

from src.config.constants import FIGURES_DIR
from src.config.study_config import StudyConfig
from src.evaluation.result_entities import StudyOutcome
from src.plotting.comparison_plot import ComparisonPlot
from src.plotting.figure_style import FigureStyle
from src.services.font_service import FontService

logger = logging.getLogger(__name__)


class ReportPipeline:
    """
    Interface for rendering the figure of the study from its outcome, so
    that the visual report can be iterated without repeating the experiment.

    Attributes:
        config (StudyConfig): Configuration of the study.
        figures_dir (Path): Folder receiving the figure.

    Methods:
        run(outcome: StudyOutcome) -> Path:
            Renders the figure and returns its location.
    """

    def __init__(self, config: StudyConfig, figures_dir: Optional[Path] = None) -> None:
        self.config: StudyConfig = config
        self.figures_dir: Path = figures_dir or FIGURES_DIR
        logger.info("Report pipeline initialization completed.")

    def run(self, outcome: StudyOutcome) -> Path:
        logger.info("Starting rendering of the report figure.")
        font_family = FontService(self.config.fonts, self.config.source).register()
        path = ComparisonPlot(FigureStyle(self.config, font_family), self.figures_dir).build(outcome)
        logger.info(f"Report figure successfully rendered. File: {path.name}.")
        return path
