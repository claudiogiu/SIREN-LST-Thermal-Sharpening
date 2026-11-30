import logging
import tomllib
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict

from src.config.constants import CONFIG_TOML_PATH

logger = logging.getLogger(__name__)


class SourceConfig(BaseModel):
    """Location of the open Planetary Computer catalogue and identifiers of the pinned Landsat scene and land cover tile."""

    model_config = ConfigDict(frozen=True)

    stac_url: str
    token_url: str
    timeout_seconds: float
    landsat_collection: str
    landsat_item: str
    temperature_asset: str
    quality_asset: str
    red_asset: str
    near_infrared_asset: str
    shortwave_infrared_asset: str
    land_cover_collection: str
    land_cover_items: List[str]
    land_cover_asset: str


class SceneConfig(BaseModel):
    """Extent, resolution, and quality screening of the urban scene under study."""

    model_config = ConfigDict(frozen=True)

    name: str
    center_latitude: float
    center_longitude: float
    fine_pixels: int
    fine_resolution_m: float
    reference_block: int
    quality_masked_bits: List[int]
    minimum_valid_share: float
    kelvin_offset: float


class ExperimentConfig(BaseModel):
    """Downscaling factors relative to the reference resolution and methods compared at each factor."""

    model_config = ConfigDict(frozen=True)

    scale_factors: List[int]
    methods: List[str]


class TsharpConfig(BaseModel):
    """Parameters of the fractional vegetation cover basis of the TsHARP thermal sharpening."""

    model_config = ConfigDict(frozen=True)

    cover_exponent: float
    lower_quantile: float
    upper_quantile: float


class SirenConfig(BaseModel):
    """Architecture of the spatial SIREN and of the covariate network, optimisation schedule, and input normalisation of the neural fields."""

    model_config = ConfigDict(frozen=True)

    hidden_features: int
    hidden_layers: int
    omega: float
    covariate_hidden_features: int
    covariate_hidden_layers: int
    learning_rate: float
    minimum_learning_rate: float
    training_steps: int
    points_per_step: int
    inference_chunk: int
    covariate_lower_quantile: float
    covariate_upper_quantile: float
    threads: int
    reuse_checkpoints: bool
    checkpoint_suffix: str


class WinnerConfig(BaseModel):
    """Image defaults of the target-aware weight perturbation that turns a SIREN into a SIREN²."""

    model_config = ConfigDict(frozen=True)

    maximum_first_scale: float
    first_rate: float
    second_slope: float


class EvaluationConfig(BaseModel):
    """Land cover classes and thresholds defining the urban heat island, its hotspots, and the effective resolution."""

    model_config = ConfigDict(frozen=True)

    built_up_classes: List[int]
    vegetated_classes: List[int]
    class_share: float
    hotspot_share: float
    coherence_threshold: float


class ReportConfig(BaseModel):
    """Title, file names, and rendering parameters of the figure and of the results table."""

    model_config = ConfigDict(frozen=True)

    title: str
    comparison_name: str
    results_name: str
    figure_scale_factor: int
    comparison_methods: List[str]
    figure_dpi: int
    zoom_half_width_m: float
    figure_width: float
    figure_height: float


class FontConfig(BaseModel):
    """Pinned location and family of the open font used by the figure, downloaded so that the rendering does not depend on the system fonts."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    commit: str
    family: str
    files: List[str]


class StyleConfig(BaseModel):
    """Visual parameters of the figure, kept apart so that the style can be iterated without code changes."""

    model_config = ConfigDict(frozen=True)

    surface: str
    text_primary: str
    text_secondary: str
    frame: str
    temperature_colormap: str
    method_labels: List[str]


class StudyConfig(BaseModel):
    """Complete configuration of the study, grouped by topic."""

    model_config = ConfigDict(frozen=True)

    source: SourceConfig
    scene: SceneConfig
    experiment: ExperimentConfig
    tsharp: TsharpConfig
    siren: SirenConfig
    winner: WinnerConfig
    evaluation: EvaluationConfig
    report: ReportConfig
    fonts: FontConfig
    style: StyleConfig
    seed: int


class StudyConfigLoader:
    """
    Interface for loading and validating the parameter sections of the single
    configuration document of the project, so that every assumption of the
    study is declared rather than embedded in the source.

    Attributes:
        config_path (Path): Filesystem location of the configuration TOML document.

    Methods:
        load() -> StudyConfig:
            Reads, validates, and returns the study configuration.
    """

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path: Path = config_path or CONFIG_TOML_PATH

    def load(self) -> StudyConfig:
        if not self.config_path.is_file():
            raise ValueError(f"The configuration file does not exist: {self.config_path}.")
        logger.info("Starting loading of the study configuration.")
        with self.config_path.open("rb") as f:
            raw = tomllib.load(f)
        config = StudyConfig(
            source=SourceConfig(**raw["source"]),
            scene=SceneConfig(**raw["scene"]),
            experiment=ExperimentConfig(**raw["experiment"]),
            tsharp=TsharpConfig(**raw["tsharp"]),
            siren=SirenConfig(**raw["siren"]),
            winner=WinnerConfig(**raw["winner"]),
            evaluation=EvaluationConfig(**raw["evaluation"]),
            report=ReportConfig(**raw["report"]),
            fonts=FontConfig(**raw["fonts"]),
            style=StyleConfig(**raw["style"]),
            seed=raw["study"]["seed"],
        )
        if any(config.scene.fine_pixels % (config.scene.reference_block * factor) != 0 for factor in config.experiment.scale_factors):
            raise ValueError("The scene size must be a multiple of the reference block multiplied by every scale factor.")
        if config.report.figure_scale_factor not in config.experiment.scale_factors:
            raise ValueError("The scale factor of the figure must be one of the experimental scale factors.")
        if len(config.style.method_labels) != len(config.experiment.methods):
            raise ValueError("Every compared method requires exactly one label.")
        if not set(config.report.comparison_methods) <= set(config.experiment.methods):
            raise ValueError("The methods compared in the maps must belong to the experiment.")
        if not 0.0 < config.evaluation.hotspot_share < 1.0:
            raise ValueError("The hotspot share must lie strictly between zero and one.")
        logger.info(
            f"Study configuration successfully loaded. "
            f"Scene: {config.scene.name}. "
            f"Landsat item: {config.source.landsat_item}. "
            f"Scale factors: {config.experiment.scale_factors}. "
            f"Methods: {len(config.experiment.methods)}. "
            f"Seed: {config.seed}. "
        )
        return config
