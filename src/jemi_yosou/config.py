"""プロジェクト設定ローダー（config/settings.yaml）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


def find_project_root(start: Optional[Path] = None) -> Path:
    """pyproject.toml または config/settings.yaml を基準にプロジェクトルートを探索する。"""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config" / "settings.yaml").exists():
            return candidate
    # パッケージ配置（src/jemi_yosou/config.py）から2階層上をフォールバック
    fallback = Path(__file__).resolve().parents[2]
    if (fallback / "config" / "settings.yaml").exists():
        return fallback
    return current


class PathsConfig(BaseModel):
    db_path: str = "data/jemi_yosou.db"
    visual_features_path: str = "data/horse_features.json"
    feature_registry_path: str = "config/feature_registry.yaml"
    models_dir: str = "data/models"
    docs_dir: str = "docs"


class ScraperTTLConfig(BaseModel):
    race_result: Optional[int] = None
    horse_profile: Optional[int] = 604800
    race_list_past: Optional[int] = None
    race_list_upcoming: Optional[int] = 1800
    shutuba: Optional[int] = 900
    odds: Optional[int] = 300


class ScraperConfig(BaseModel):
    min_sleep_sec: float = Field(default=0.8, ge=0.5)
    max_sleep_sec: float = Field(default=1.6, ge=0.5)
    timeout_sec: float = 20.0
    max_retries: int = 5
    backoff_base_sec: float = 2.0
    cooldown_429_sec: float = 30.0
    cooldown_403_sec: float = 8.0
    batch_pause_every: int = 0
    batch_pause_min_sec: float = 30.0
    batch_pause_max_sec: float = 60.0
    consecutive_403_limit: int = 0
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    ttl_seconds: ScraperTTLConfig = Field(default_factory=ScraperTTLConfig)

    def with_profile(self, profile: str) -> "ScraperConfig":
        """用途別（default / backfill / pedigree）の安全レート制御プロファイルを返す。"""
        name = (profile or "default").strip().lower()
        if name in {"default", "normal"}:
            return self.model_copy(deep=True)
        if name == "backfill":
            return self.model_copy(
                deep=True,
                update={
                    "min_sleep_sec": max(self.min_sleep_sec, 2.0),
                    "max_sleep_sec": max(self.max_sleep_sec, 3.8),
                    "batch_pause_every": 100,
                    "batch_pause_min_sec": 30.0,
                    "batch_pause_max_sec": 60.0,
                    "consecutive_403_limit": 3,
                    "cooldown_403_sec": max(self.cooldown_403_sec, 12.0),
                },
            )
        if name == "pedigree":
            return self.model_copy(
                deep=True,
                update={
                    "min_sleep_sec": max(self.min_sleep_sec, 2.2),
                    "max_sleep_sec": max(self.max_sleep_sec, 4.0),
                    "batch_pause_every": 80,
                    "batch_pause_min_sec": 35.0,
                    "batch_pause_max_sec": 65.0,
                    "consecutive_403_limit": 3,
                    "cooldown_403_sec": max(self.cooldown_403_sec, 15.0),
                },
            )
        raise ValueError(f"未対応のスクレイパープロファイルです: {profile}（default / backfill / pedigree）")


class Layer2VisualConfig(BaseModel):
    full_weight_days: int = 60
    half_weight_days: int = 90
    full_weight: float = 1.0
    half_weight: float = 0.5
    expired_weight: float = 0.0


class SimulationConfig(BaseModel):
    n_trials: int = 5000
    random_seed: int = 42


class ProjectConfig(BaseModel):
    name: str = "jemi_yosou_3"
    version: str = "3.2.0"
    timezone: str = "Asia/Tokyo"


class StrategyConfig(BaseModel):
    ev_buy_threshold: float = 1.15
    wide_ev_threshold: float = 1.20
    sanrenpuku_form12_ev_threshold: float = 1.15
    wide_nagashi3_ev_threshold: float = 1.20
    wide_nagashi3_unit_yen: int = 300
    sanrenpuku_box5_ev_threshold: float = 1.10
    baseline_box_size: int = 5
    baseline_box_cost_yen: int = 1000
    min_valid_runners: int = 8
    exclude_newcomer_races: bool = True
    exclude_obstacle_races: bool = True


class AuditConfig(BaseModel):
    vif_warning_threshold: float = 5.0
    vif_error_threshold: float = 10.0
    correlation_warning_threshold: float = 0.80


class Settings(BaseModel):
    project_root: Path = Field(default_factory=find_project_root)
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    layer2_visual: Layer2VisualConfig = Field(default_factory=Layer2VisualConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p).resolve()

    @property
    def project_version(self) -> str:
        return self.project.version

    @property
    def db_file(self) -> Path:
        return self.resolve_path(self.paths.db_path)

    @property
    def visual_features_file(self) -> Path:
        return self.resolve_path(self.paths.visual_features_path)

    @property
    def feature_registry_file(self) -> Path:
        return self.resolve_path(self.paths.feature_registry_path)

    @property
    def models_dir_path(self) -> Path:
        return self.resolve_path(self.paths.models_dir)

    @property
    def docs_dir_path(self) -> Path:
        return self.resolve_path(self.paths.docs_dir)


def load_settings(
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Settings:
    """settings.yaml を読み込んで Settings インスタンスを返す。"""
    root = project_root.resolve() if project_root else find_project_root()
    path = config_path or (root / "config" / "settings.yaml")
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Settings(
        project_root=root,
        project=ProjectConfig(**raw.get("project", {})),
        paths=PathsConfig(**raw.get("paths", {})),
        scraper=ScraperConfig(**raw.get("scraper", {})),
        layer2_visual=Layer2VisualConfig(**raw.get("layer2_visual", {})),
        simulation=SimulationConfig(**raw.get("simulation", {})),
        strategy=StrategyConfig(**raw.get("strategy", {})),
        audit=AuditConfig(**raw.get("audit", {})),
    )
