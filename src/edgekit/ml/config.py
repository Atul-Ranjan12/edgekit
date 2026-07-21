"""ML experiment configuration — the dataclasses the rest of the subpackage reads.

Generalised from the GBP research build to price units (no FX-pip assumptions), so
the same labeller/walk-forward drives any instrument. YAML I/O is optional and
lazy-imported so ``import edgekit.ml`` needs only numpy + pandas.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class LabelConfig:
    """Triple-barrier geometry, in *price* units (stop = ``stop_atr_mult * ATR``).

    ``rr`` sets the take-profit as a multiple of the stop distance. ``min_stop`` /
    ``max_stop`` clamp the ATR stop (None = no clamp). ``eod_flatten`` adds an
    intraday vertical barrier at ``eod_hour_utc`` / day change (FX/futures session);
    leave False for 24/7 assets. ``cost_in_label`` widens the TP by ``cost`` so a
    labelled win must clear costs.
    """
    rr: float = 2.0
    stop_atr_mult: float = 1.0
    atr_period: int = 14
    min_stop: float | None = None
    max_stop: float | None = None
    horizon_bars: int = 48          # vertical barrier in bars
    eod_flatten: bool = False
    eod_hour_utc: int = 21
    cost_in_label: bool = False


@dataclass
class SessionConfig:
    """UTC session windows (used only by session-aware feature families)."""
    london_start: int = 7
    london_end: int = 16
    overlap_start: int = 12
    overlap_end: int = 16
    mode: str = "london_and_overlap"


@dataclass
class WalkForwardConfig:
    """Rolling out-of-sample walk: train ``train_days``, test ``test_hours`` ahead,
    with an ``embargo_hours`` gap (>= label horizon) so no train label's outcome can
    leak into the test window."""
    train_days: float = 7.0
    test_hours: float = 4.0
    embargo_hours: float = 4.0
    dev_lookback_days: float = 365     # only walk the last N days (0 = all)
    inner_val_frac: float = 0.3        # tail of each train window for early-stop/threshold


@dataclass
class ModelConfig:
    """Which model to fit and any hyperparameter overrides."""
    name: str = "hgb"                  # "rf" | "xgb" | "lgbm" | "hgb"
    params: dict = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Single source of truth for a run — reproducible from the config alone."""
    experiment_id: str = "exp"
    data_path: str = ""
    bar_minutes: int = 5
    holdout_frac: float = 0.2
    feature_families: list[str] = field(default_factory=lambda: [
        "price", "atr", "trend", "macd", "structure", "volume", "time", "mtf"])
    label: LabelConfig = field(default_factory=LabelConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    wf: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    models: list[ModelConfig] = field(default_factory=lambda: [ModelConfig("hgb")])
    seed: int = 7
    shuffle_labels: bool = False
    out_root: str = "."

    def logs_dir(self) -> Path:
        return Path(self.out_root) / "logs" / self.experiment_id

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        import yaml  # lazy: keeps core deps numpy+pandas
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        raw = dict(raw)
        raw["label"] = LabelConfig(**(raw.get("label") or {}))
        raw["session"] = SessionConfig(**(raw.get("session") or {}))
        raw["wf"] = WalkForwardConfig(**(raw.get("wf") or {}))
        raw["models"] = [ModelConfig(**m) for m in raw.get("models", [])] or [ModelConfig("hgb")]
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
