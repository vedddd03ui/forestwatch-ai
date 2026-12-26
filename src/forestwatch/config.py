"""Centralised, validated configuration loading (YAML -> dataclasses)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError

DEFAULT_CATALOGS: dict[str, dict[str, Any]] = {
    "planetary_computer": {
        "stac_url": "https://planetarycomputer.microsoft.com/api/stac/v1",
        "collection": "sentinel-2-l2a",
        "sign": "planetary_computer",
        "downloadable": True,
        "assets": {"B02": "B02", "B03": "B03", "B04": "B04", "B08": "B08",
                   "B11": "B11", "B12": "B12", "SCL": "SCL"},
    },
    "earth_search": {
        "stac_url": "https://earth-search.aws.element84.com/v1",
        "collection": "sentinel-2-l2a",
        "sign": None,
        "downloadable": True,
        "assets": {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir",
                   "B11": "swir16", "B12": "swir22", "SCL": "scl"},
    },
    "copernicus_dse": {
        "stac_url": "https://stac.dataspace.copernicus.eu/v1",
        "collection": "sentinel-2-l2a",
        "sign": None,
        "downloadable": False,  # diagnostics only: assets need S3 credentials
        "assets": {},
    },
}


@dataclass(frozen=True)
class ProjectCfg:
    name: str = "forestwatch"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "outputs"
    model_dir: str = "models"


@dataclass(frozen=True)
class AOICfg:
    name: str = "aoi"
    bbox: tuple[float, float, float, float] | None = None  # W, S, E, N (EPSG:4326)
    geojson: str | None = None


@dataclass(frozen=True)
class PeriodCfg:
    name: str
    start: str
    end: str


@dataclass(frozen=True)
class SearchCfg:
    catalog: str = "planetary_computer"
    fallback_catalog: str | None = "earth_search"
    max_cloud_cover: float = 30.0
    scenes_per_period: int = 1
    timeout_s: float = 30.0
    retries: int = 3
    periods: tuple[PeriodCfg, ...] = ()


@dataclass(frozen=True)
class ProcessingCfg:
    resolution_m: float = 10.0
    max_pixels: int = 25_000_000
    invalid_scl_classes: tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)
    cloud_like_scl_classes: tuple[int, ...] = (3, 8, 9, 10)
    cloud_buffer_px: int = 2
    min_valid_fraction: float = 0.5


@dataclass(frozen=True)
class ChangeCfg:
    forest_threshold: float = 0.5
    min_area_ha: float = 0.5
    connectivity: int = 8
    persistence_confirmations: int = 1


@dataclass(frozen=True)
class ReferenceCfg:
    worldcover_collection: str = "esa-worldcover"
    worldcover_year: int = 2021
    worldcover_tree_class: int = 10
    hansen_base_url: str = "https://storage.googleapis.com/earthenginepartners-hansen"
    hansen_version: str = "GFC-2024-v1.12"
    # Temporal compatibility between imagery acquisition dates and the label period
    # (WorldCover year). Observations outside [Jan 1 - tol, Dec 31 + tol] are EXCLUDED from training
    # unless allow_temporal_mismatch is explicitly set to true.
    label_period_tolerance_days: int = 0
    allow_temporal_mismatch: bool = False


@dataclass(frozen=True)
class Config:
    project: ProjectCfg = field(default_factory=ProjectCfg)
    aoi: AOICfg = field(default_factory=AOICfg)
    search: SearchCfg = field(default_factory=SearchCfg)
    processing: ProcessingCfg = field(default_factory=ProcessingCfg)
    change: ChangeCfg = field(default_factory=ChangeCfg)
    reference: ReferenceCfg = field(default_factory=ReferenceCfg)
    catalogs: dict[str, dict[str, Any]] = field(default_factory=lambda: dict(DEFAULT_CATALOGS))

    def catalog(self, name: str) -> dict[str, Any]:
        if name not in self.catalogs:
            raise ConfigError(f"Unknown catalog '{name}'. Known: {sorted(self.catalogs)}")
        return self.catalogs[name]


def _build(cls: type, data: dict[str, Any] | None, section: str):
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"Unknown keys in '{section}': {sorted(unknown)}")
    for key, value in list(data.items()):
        if isinstance(value, list):
            data[key] = tuple(value)
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"Invalid '{section}' section: {exc}") from exc


def _iso(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def validate(cfg: Config) -> Config:
    """Raise ConfigError for logically invalid settings."""
    if cfg.aoi.bbox is not None:
        if len(cfg.aoi.bbox) != 4:
            raise ConfigError("aoi.bbox must have four numbers: [west, south, east, north]")
        w, s, e, n = cfg.aoi.bbox
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ConfigError(f"aoi.bbox out of range or not ordered W<E, S<N: {cfg.aoi.bbox}")
    if not 0 <= cfg.search.max_cloud_cover <= 100:
        raise ConfigError("search.max_cloud_cover must be within 0-100")
    if cfg.search.scenes_per_period < 1:
        raise ConfigError("search.scenes_per_period must be >= 1")
    if cfg.processing.resolution_m <= 0:
        raise ConfigError("processing.resolution_m must be positive")
    if not 0 < cfg.change.forest_threshold < 1:
        raise ConfigError("change.forest_threshold must be in (0, 1)")
    if cfg.change.min_area_ha < 0:
        raise ConfigError("change.min_area_ha must be >= 0")
    if cfg.change.connectivity not in (4, 8):
        raise ConfigError("change.connectivity must be 4 or 8")
    if cfg.change.persistence_confirmations < 1:
        raise ConfigError("change.persistence_confirmations must be >= 1")
    if cfg.reference.label_period_tolerance_days < 0:
        raise ConfigError("reference.label_period_tolerance_days must be >= 0")
    if not 0 <= cfg.processing.min_valid_fraction <= 1:
        raise ConfigError("processing.min_valid_fraction must be within 0-1")
    for p in cfg.search.periods:
        if date.fromisoformat(p.start) > date.fromisoformat(p.end):
            raise ConfigError(f"Period '{p.name}' starts after it ends")
    names = [cfg.search.catalog] + ([cfg.search.fallback_catalog] if cfg.search.fallback_catalog else [])
    for n in names:
        cfg.catalog(n)
    return cfg


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Cannot parse YAML {path}: {exc}") from exc
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> Config:
    allowed = {"project", "aoi", "search", "processing", "change", "reference", "catalogs"}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"Unknown top-level config keys: {sorted(unknown)}")
    search_raw = dict(raw.get("search") or {})
    periods = []
    for p in search_raw.pop("periods", []) or []:
        p = {k: _iso(v) for k, v in dict(p).items()}
        periods.append(_build(PeriodCfg, p, "search.periods"))
    search = _build(SearchCfg, search_raw, "search")
    search = dataclasses.replace(search, periods=tuple(periods))
    catalogs = dict(DEFAULT_CATALOGS)
    for name, override in (raw.get("catalogs") or {}).items():
        catalogs[name] = {**catalogs.get(name, {}), **override}
    cfg = Config(
        project=_build(ProjectCfg, raw.get("project"), "project"),
        aoi=_build(AOICfg, raw.get("aoi"), "aoi"),
        search=search,
        processing=_build(ProcessingCfg, raw.get("processing"), "processing"),
        change=_build(ChangeCfg, raw.get("change"), "change"),
        reference=_build(ReferenceCfg, raw.get("reference"), "reference"),
        catalogs=catalogs,
    )
    return validate(cfg)


# ----------------------------------------------------------------- model config
@dataclass(frozen=True)
class UNetCfg:
    base_channels: int = 16
    depth: int = 4
    dropout: float = 0.1


@dataclass(frozen=True)
class TrainCfg:
    patch_size: int = 128
    patch_stride: int = 64
    batch_size: int = 8
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dice_weight: float = 0.5
    max_pos_weight: float = 20.0
    early_stopping_patience: int = 8
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    num_workers: int = 0
    min_patch_valid_fraction: float = 0.8
    seed: int = 42


@dataclass(frozen=True)
class SplitCfg:
    block_px: int = 128
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    buffer_px: int = 32


@dataclass(frozen=True)
class ModelConfig:
    unet: UNetCfg = field(default_factory=UNetCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    split: SplitCfg = field(default_factory=SplitCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_model_config(path: str | Path) -> ModelConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Model config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - {"unet", "train", "split"}
    if unknown:
        raise ConfigError(f"Unknown model config keys: {sorted(unknown)}")
    mc = ModelConfig(
        unet=_build(UNetCfg, raw.get("unet"), "unet"),
        train=_build(TrainCfg, raw.get("train"), "train"),
        split=_build(SplitCfg, raw.get("split"), "split"),
    )
    if mc.unet.depth < 1 or mc.unet.base_channels < 1:
        raise ConfigError("unet.depth and unet.base_channels must be >= 1")
    if mc.train.patch_size % (2 ** mc.unet.depth) != 0:
        raise ConfigError("train.patch_size must be divisible by 2**unet.depth")
    total = mc.split.train_fraction + mc.split.val_fraction + mc.split.test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ConfigError("split fractions must sum to 1")
    if mc.split.block_px < mc.train.patch_size:
        raise ConfigError("split.block_px must be >= train.patch_size")
    return mc
