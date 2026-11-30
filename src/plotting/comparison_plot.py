import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from src.domain.entities import DownscalingMethod, MetricField
from src.evaluation.result_entities import StudyOutcome
from src.plotting.figure_style import FigureStyle

logger = logging.getLogger(__name__)

_COLUMNS: int = 3
_PANEL_TITLE_SIZE: float = 11.5
_PANEL_SUBTITLE_SIZE: float = 10.0
_COLORBAR_LABEL_SIZE: float = 10.5
_FOOTNOTE_SIZE: float = 8.5
_RESOLUTION_DIGITS: int = -1
_LIMIT_QUANTILES: Tuple[float, float] = (0.02, 0.98)


class ComparisonPlot:
    """
    Interface for rendering the single landscape figure of the study: the
    reference and the coarse input side by side, followed by the
    reconstruction of every method over the city, with a shared temperature
    scale and the mean absolute error and effective resolution of each method against the reference, so that every
    reconstruction is read against the data it was derived from.

    Attributes:
        style (FigureStyle): Visual identity of the figure.
        figures_dir (Path): Folder receiving the figure.

    Methods:
        _metrics(outcome: StudyOutcome) -> Dict[str, Dict[str, float]]:
            Returns the metrics of every method at the figure factor.

        _panels(outcome: StudyOutcome) -> List[Tuple[str, str, np.ndarray]]:
            Returns the title, the caption, and the field of every panel.

        _draw(axes: Axes, field: np.ndarray, limits: Tuple[float, float]) -> object:
            Draws a temperature map and returns its image artist.

        build(outcome: StudyOutcome) -> Path:
            Renders the landscape figure and returns its location.
    """

    def __init__(self, style: FigureStyle, figures_dir: Path) -> None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        self.style: FigureStyle = style
        self.figures_dir: Path = figures_dir
        logger.info("Comparison plot initialization completed.")

    def _metrics(self, outcome: StudyOutcome) -> Dict[str, Dict[str, float]]:
        factor = self.style.config.report.figure_scale_factor
        return {
            row[MetricField.METHOD.value]: row
            for row in outcome.metrics
            if row[MetricField.SCALE_FACTOR.value] == factor
        }

    def _panels(self, outcome: StudyOutcome) -> List[Tuple[str, str, np.ndarray]]:
        config = self.style.config
        reference_resolution = config.scene.fine_resolution_m * config.scene.reference_block
        coarse_resolution = reference_resolution * config.report.figure_scale_factor
        metrics = self._metrics(outcome)
        panels = [
            (f"Reference ({reference_resolution:.0f} m)", "Landsat 8 LST", outcome.reference),
            (f"Input ({coarse_resolution:.0f} m)", "Block-Averaged LST", outcome.coarse),
        ]
        for name in config.report.comparison_methods:
            method = DownscalingMethod(name)
            mae = metrics[name][MetricField.MAE.value]
            resolution = round(metrics[name][MetricField.EFFECTIVE_RESOLUTION_M.value], _RESOLUTION_DIGITS)
            panels.append((self.style.label(method), f"MAE {mae:.2f} °C - Eff. Res. {resolution:.0f} m", outcome.fields[method]))
        return [(f"({chr(ord('a') + index)}) {title}", caption, field) for index, (title, caption, field) in enumerate(panels)]

    def _draw(self, axes: Axes, field: np.ndarray, limits: Tuple[float, float]) -> object:
        image = axes.imshow(field, cmap=self.style.config.style.temperature_colormap, vmin=limits[0], vmax=limits[1], interpolation="nearest")
        self.style.map_axes(axes)
        return image

    def build(self, outcome: StudyOutcome) -> Path:
        logger.info("Starting rendering of the comparison maps.")
        config = self.style.config
        style = config.style
        report = config.report
        panels = self._panels(outcome)
        reference_resolution = config.scene.fine_resolution_m * config.scene.reference_block
        half_width = int(report.zoom_half_width_m / reference_resolution)
        shape = outcome.reference.shape
        rows, columns = self.style.window((shape[0] // 2, shape[1] // 2), half_width, shape)
        valid = outcome.reference[rows, columns][outcome.reference_valid[rows, columns]]
        limits = (float(np.quantile(valid, _LIMIT_QUANTILES[0])), float(np.quantile(valid, _LIMIT_QUANTILES[1])))
        row_count = math.ceil(len(panels) / _COLUMNS)
        figure, grid = plt.subplots(row_count, _COLUMNS, figsize=(report.figure_width, report.figure_height), facecolor=style.surface)
        image = None
        for axes, (title, caption, field) in zip(grid.flat, panels, strict=True):
            image = self._draw(axes, field[rows, columns], limits)
            axes.set_title(title, fontsize=_PANEL_TITLE_SIZE, fontweight="bold", color=style.text_primary, pad=19)
            axes.text(0.5, 1.02, caption, transform=axes.transAxes, ha="center", va="bottom", fontsize=_PANEL_SUBTITLE_SIZE, color=style.text_secondary)
        figure.subplots_adjust(left=0.2, right=0.8, top=0.81, bottom=0.17, wspace=0.06, hspace=0.3)
        colorbar_axes = figure.add_axes([0.3, 0.115, 0.4, 0.016])
        colorbar = figure.colorbar(image, cax=colorbar_axes, orientation="horizontal", extend="both")
        colorbar.set_label("Land Surface Temperature (°C)", fontsize=_COLORBAR_LABEL_SIZE, color=style.text_primary)
        colorbar.outline.set_edgecolor(style.frame)
        colorbar.ax.tick_params(colors=style.text_secondary)
        acquisition = outcome.scene.acquisition
        subtitle = (
            f"Landsat 8 TIRS Collection 2 Level-2 Surface Temperature, {acquisition[:10]} {acquisition[11:16]} UTC"
        )
        self.style.title_block(figure, subtitle)
        figure.text(0.5, 0.012, "Landsat data courtesy of the U.S. Geological Survey.", ha="center", va="bottom", fontsize=_FOOTNOTE_SIZE, color=style.text_secondary)
        path = self.style.save(figure, self.figures_dir / report.comparison_name)
        logger.info(f"Comparison maps successfully rendered. Panels: {len(panels)}.")
        return path
