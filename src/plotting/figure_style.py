import logging
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config.study_config import StudyConfig
from src.domain.entities import DownscalingMethod

logger = logging.getLogger(__name__)

_TITLE_SIZE: float = 20.0
_SUBTITLE_SIZE: float = 12.5
_TITLE_MARGIN_INCHES: float = 0.12
_SUBTITLE_GAP_INCHES: float = 0.42


class FigureStyle:
    """
    Interface for the visual identity of the figure of the study:
    font, surface, method labels, map axes, and the title block,
    so that the figure is rendered with a restrained and consistent style.

    Attributes:
        config (StudyConfig): Configuration of the study, including report and style.

    Methods:
        label(method: DownscalingMethod) -> str:
            Returns the display label of a method.

        map_axes(axes: Axes) -> None:
            Removes ticks and frames a map panel with the neutral frame color.

        window(center: Tuple[int, int], half_width: int, shape: Tuple[int, int]) -> Tuple[slice, slice]:
            Returns the row and column slices of a square window clipped to the grid.

        title_block(figure: Figure, subtitle: str) -> None:
            Draws the bold title and the secondary subtitle at the top of a figure.

        save(figure: Figure, path: Path) -> Path:
            Saves the figure with the configured resolution and returns its location.
    """

    def __init__(self, config: StudyConfig, font_family: str) -> None:
        self.config: StudyConfig = config
        plt.rcParams["font.family"] = font_family
        plt.rcParams["mathtext.fontset"] = "custom"
        for role in ("rm", "it", "bf", "sf", "cal", "tt"):
            plt.rcParams[f"mathtext.{role}"] = font_family
        logger.info(f"Figure style initialization completed. Font family: {font_family}.")

    def label(self, method: DownscalingMethod) -> str:
        return self.config.style.method_labels[self.config.experiment.methods.index(method.value)]

    def map_axes(self, axes: Axes) -> None:
        axes.set_xticks([])
        axes.set_yticks([])
        for side in axes.spines.values():
            side.set_color(self.config.style.frame)
            side.set_linewidth(0.8)

    def window(self, center: Tuple[int, int], half_width: int, shape: Tuple[int, int]) -> Tuple[slice, slice]:
        rows = slice(max(0, center[0] - half_width), min(shape[0], center[0] + half_width))
        columns = slice(max(0, center[1] - half_width), min(shape[1], center[1] + half_width))
        return rows, columns

    def title_block(self, figure: Figure, subtitle: str) -> None:
        style = self.config.style
        height = figure.get_figheight()
        title_position = 1.0 - _TITLE_MARGIN_INCHES / height
        figure.text(0.5, title_position, self.config.report.title, ha="center", va="top", fontsize=_TITLE_SIZE, fontweight="bold", color=style.text_primary)
        figure.text(0.5, title_position - _SUBTITLE_GAP_INCHES / height, subtitle, ha="center", va="top", fontsize=_SUBTITLE_SIZE, color=style.text_secondary)

    def save(self, figure: Figure, path: Path) -> Path:
        figure.savefig(path, dpi=self.config.report.figure_dpi, facecolor=self.config.style.surface, metadata={"Software": None})
        plt.close(figure)
        logger.info(f"Figure successfully rendered. File: {path.name}.")
        return path

