"""Strict YAML configuration loader and namespace-consistency validator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from forecast_lab.contracts import (
    AvailabilityPolicy,
    ConfigContractError,
    FeaturePolicy,
    Namespace,
    NamespaceViolationError,
    assert_predictor_allowlist_safe,
    sha256_json,
)

TOP_LEVEL_KEYS = {
    "schema_version",
    "namespace",
    "dataset_id",
    "seed",
    "data",
    "splits",
    "features",
    "models",
    "selection",
    "inference",
    "budget",
    "rights",
}

DATA_KEYS = {
    "raw_dir",
    "label_availability",
    "observation_delay_ticks",
    "label_delay_ticks",
    "synthetic",
    "public",
    "kaggle",
}

SYNTHETIC_KEYS = {
    "generator_version",
    "scenario",
    "scenarios",
    "seed",
    "groups",
    "ticks",
    "leads",
    "feature_count",
    "asof_lags",
    "asof_roll_window",
}

PUBLIC_KEYS = {
    "dataset_name",
    "stations",
    "leads",
    "timezone",
    "dev_start",
    "dev_end",
    "lockbox_start",
    "lockbox_end",
    "asof_lags",
    "asof_roll_windows",
}

KAGGLE_KEYS = {
    "train_path",
    "leads",
    "allow_external_data",
    "allow_submission",
    "rights_confirmed",
    "historical_exposure",
}

SPLITS_KEYS = {
    "final_fraction",
    "dev_folds",
    "inner_val_fraction",
    "gap_groups",
    "cutoff",
    "exposure_status",
}

FEATURES_KEYS = {
    "policy",
    "allowed_numeric",
    "categoricals",
    "include_origin_numeric",
    "imputation",
    "clip",
    "add_missing_indicators",
}

MODELS_KEYS = {
    "names",
    "ridge",
    "lgbm",
    "device",
    "threads",
}

SELECTION_KEYS = {
    "primary_metric",
    "tie_tolerance",
    "trial_budget",
}

INFERENCE_KEYS = {
    "batch_sizes",
    "parity_atol",
    "parity_rtol",
    "repeats",
    "workload_rows",
    "workload_features",
}

BUDGET_KEYS = {
    "max_seconds",
    "max_rows",
    "max_rss_mb",
}

RIGHTS_KEYS = {
    "license_id",
    "use_allowed",
    "redistribution_allowed",
    "allow_external_data",
    "allow_submission",
}

VALID_MODELS = {"zero", "mean", "ridge", "lgbm"}
VALID_IMPUTATION = {"fold_median", "native_missing"}
VALID_CLIP = {"none", "fit_target_percentile_0p1_99p9_buffer10"}
VALID_CUTOFF = {"strict_before_val_origin"}
VALID_PRIMARY_METRICS = {"raw_skill", "weighted_rmse", "mae", "mase"}
VALID_SCENARIOS = {
    "STATIONARY",
    "ABRUPT_DRIFT",
    "GRADUAL_DRIFT",
    "RECURRING",
    "LOW_SNR",
    "MISSING_OUTAGE",
    "COLD_START",
    "DELAYED_LABEL",
    "IRREGULAR_TIME",
    "LINEAR_TEACHER",
}


def _check_keys(section_name: str, data: dict[str, Any], allowed: set[str]) -> None:
    if not isinstance(data, dict):
        raise ConfigContractError(f"Config section '{section_name}' must be a mapping.")
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ConfigContractError(
            f"Unknown field(s) in config section '{section_name}': {sorted(unknown)}"
        )


@dataclass(frozen=True)
class SyntheticConfig:
    generator_version: str = "chronoshift-v1"
    scenario: str = "STATIONARY"
    scenarios: list[str] = field(default_factory=list)
    seed: int = 101
    groups: int = 6
    ticks: int = 240
    leads: list[int] = field(default_factory=lambda: [1, 3, 6, 12])
    feature_count: int = 8
    asof_lags: list[int] = field(default_factory=lambda: [1, 3, 6])
    asof_roll_window: int = 6


@dataclass(frozen=True)
class SplitsConfig:
    final_fraction: float = 0.15
    dev_folds: list[list[float]] = field(
        default_factory=lambda: [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]]
    )
    inner_val_fraction: float = 0.15
    gap_groups: int = 0
    cutoff: str = "strict_before_val_origin"
    exposure_status: str = "synthetic_same_author_locked"


@dataclass(frozen=True)
class FeaturesConfig:
    policy: str = "public_asof"
    allowed_numeric: list[str] = field(default_factory=list)
    categoricals: list[str] = field(default_factory=lambda: ["series_id", "horizon_id"])
    include_origin_numeric: bool = False
    imputation: str = "fold_median"
    clip: str = "fit_target_percentile_0p1_99p9_buffer10"
    add_missing_indicators: bool = False


@dataclass(frozen=True)
class ModelsConfig:
    names: list[str] = field(default_factory=lambda: ["zero", "mean", "ridge", "lgbm"])
    ridge: dict[str, Any] = field(default_factory=lambda: {"alpha": 1.0})
    lgbm: dict[str, Any] = field(
        default_factory=lambda: {
            "num_leaves": 15,
            "max_depth": 4,
            "min_data_in_leaf": 20,
            "learning_rate": 0.05,
            "max_rounds": 150,
            "patience": 20,
            "max_bin": 63,
            "lambda_l1": 1.0,
            "lambda_l2": 1.0,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
        }
    )
    device: str = "cpu"
    threads: int = 4


@dataclass(frozen=True)
class SelectionConfig:
    primary_metric: str = "raw_skill"
    tie_tolerance: float = 1e-6
    trial_budget: int = 1


@dataclass(frozen=True)
class InferenceConfig:
    batch_sizes: list[int] = field(default_factory=lambda: [4096, 16384])
    parity_atol: float = 1e-6
    parity_rtol: float = 1e-5
    repeats: int = 3
    workload_rows: int = 50_000
    workload_features: int = 86


@dataclass(frozen=True)
class BudgetConfig:
    max_seconds: int = 600
    max_rows: int = 100_000
    max_rss_mb: int = 2048


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int
    namespace: str
    dataset_id: str
    seed: int
    raw_dir: str
    label_availability: str
    observation_delay_ticks: int
    label_delay_ticks: int
    synthetic: SyntheticConfig | None
    public: dict[str, Any] | None
    kaggle: dict[str, Any] | None
    splits: SplitsConfig
    features: FeaturesConfig
    models: ModelsConfig
    selection: SelectionConfig
    inference: InferenceConfig
    budget: BudgetConfig
    rights: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        data_sec: dict[str, Any] = {
            "raw_dir": self.raw_dir,
            "label_availability": self.label_availability,
            "observation_delay_ticks": self.observation_delay_ticks,
            "label_delay_ticks": self.label_delay_ticks,
        }
        if self.synthetic is not None:
            data_sec["synthetic"] = asdict(self.synthetic)
        if self.public is not None:
            data_sec["public"] = dict(self.public)
        if self.kaggle is not None:
            data_sec["kaggle"] = dict(self.kaggle)
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "namespace": self.namespace,
            "dataset_id": self.dataset_id,
            "seed": self.seed,
            "data": data_sec,
            "splits": asdict(self.splits),
            "features": asdict(self.features),
            "models": asdict(self.models),
            "selection": asdict(self.selection),
            "inference": asdict(self.inference),
            "budget": asdict(self.budget),
        }
        if self.rights:
            out["rights"] = dict(self.rights)
        return out

    def config_sha256(self) -> str:
        return sha256_json(self.to_dict())


def validate_config_dict(raw: dict[str, Any]) -> ExperimentConfig:
    _check_keys("root", raw, TOP_LEVEL_KEYS)

    schema_version = raw.get("schema_version")
    if schema_version != 2:
        raise ConfigContractError(f"Unsupported schema_version={schema_version!r}; expected 2.")

    ns_raw = raw.get("namespace")
    try:
        ns = Namespace(ns_raw)
    except ValueError as exc:
        raise ConfigContractError(
            f"Invalid namespace={ns_raw!r}; must be one of {[n.value for n in Namespace]}"
        ) from exc

    dataset_id = str(raw.get("dataset_id", "")).strip()
    if not dataset_id:
        raise ConfigContractError("dataset_id must be a non-empty string.")

    seed = int(raw.get("seed", 42))

    data_sec = raw.get("data", {})
    _check_keys("data", data_sec, DATA_KEYS)
    raw_dir = str(data_sec.get("raw_dir", "")).strip()
    if not raw_dir:
        raise ConfigContractError("data.raw_dir must be specified.")

    avail_raw = data_sec.get("label_availability")
    try:
        avail = AvailabilityPolicy(avail_raw)
    except ValueError as exc:
        raise ConfigContractError(
            f"Invalid data.label_availability={avail_raw!r}; expected 'known' or 'unknown'."
        ) from exc

    obs_delay = int(data_sec.get("observation_delay_ticks", 0))
    label_delay = int(data_sec.get("label_delay_ticks", 0))
    if obs_delay < 0 or label_delay < 0:
        raise ConfigContractError("observation_delay_ticks and label_delay_ticks must be >= 0.")

    synth_cfg: SyntheticConfig | None = None
    public_cfg: dict[str, Any] | None = None
    kaggle_cfg: dict[str, Any] | None = None

    if "synthetic" in data_sec and data_sec["synthetic"] is not None:
        if ns != Namespace.SYNTHETIC_LAB:
            raise NamespaceViolationError(
                f"data.synthetic section is only permitted in SYNTHETIC_LAB, not {ns.value}."
            )
        s = data_sec["synthetic"]
        _check_keys("data.synthetic", s, SYNTHETIC_KEYS)
        scenario = str(s.get("scenario", "STATIONARY"))
        scenarios = [str(x) for x in s.get("scenarios", [])]
        for sc in ([scenario] + scenarios):
            if sc not in VALID_SCENARIOS:
                raise ConfigContractError(f"Unsupported synthetic scenario: '{sc}'")
        leads = [int(h) for h in s.get("leads", [1, 3, 6, 12])]
        if not leads or any(h <= 0 for h in leads):
            raise ConfigContractError("synthetic.leads must be positive integers.")
        synth_cfg = SyntheticConfig(
            generator_version=str(s.get("generator_version", "chronoshift-v1")),
            scenario=scenario,
            scenarios=scenarios,
            seed=int(s.get("seed", 101)),
            groups=int(s.get("groups", 6)),
            ticks=int(s.get("ticks", 240)),
            leads=leads,
            feature_count=int(s.get("feature_count", 8)),
            asof_lags=[int(l) for l in s.get("asof_lags", [1, 3, 6])],
            asof_roll_window=int(s.get("asof_roll_window", 6)),
        )
        if synth_cfg.groups < 1 or synth_cfg.ticks < 20 or synth_cfg.feature_count < 3:
            raise ConfigContractError(
                "synthetic config requires groups>=1, ticks>=20, feature_count>=3."
            )

    if "public" in data_sec and data_sec["public"] is not None:
        if ns != Namespace.PUBLIC_FORECAST:
            raise NamespaceViolationError(
                f"data.public section is only permitted in PUBLIC_FORECAST, not {ns.value}."
            )
        p = data_sec["public"]
        _check_keys("data.public", p, PUBLIC_KEYS)
        public_cfg = dict(p)

    if "kaggle" in data_sec and data_sec["kaggle"] is not None:
        if ns != Namespace.KAGGLE_TRAIN_ONLY:
            raise NamespaceViolationError(
                f"data.kaggle section is only permitted in KAGGLE_TRAIN_ONLY, not {ns.value}."
            )
        k = data_sec["kaggle"]
        _check_keys("data.kaggle", k, KAGGLE_KEYS)
        if k.get("leads") is not None:
            raise ConfigContractError(
                "KAGGLE_TRAIN_ONLY forbids data.kaggle.leads (horizon codes are categories, not lead steps)."
            )
        if k.get("allow_external_data", False) is not False:
            raise NamespaceViolationError("KAGGLE_TRAIN_ONLY forbids allow_external_data=true.")
        if k.get("allow_submission", False) is not False:
            raise NamespaceViolationError("KAGGLE_TRAIN_ONLY forbids allow_submission=true in V2.")
        kaggle_cfg = dict(k)

    splits_sec = raw.get("splits", {})
    _check_keys("splits", splits_sec, SPLITS_KEYS)
    final_fraction = float(splits_sec.get("final_fraction", 0.15))
    inner_val_fraction = float(splits_sec.get("inner_val_fraction", 0.15))
    gap_groups = int(splits_sec.get("gap_groups", 0))
    cutoff = str(splits_sec.get("cutoff", "strict_before_val_origin"))
    if not (0.0 < final_fraction < 0.5):
        raise ConfigContractError("splits.final_fraction must be in (0, 0.5).")
    if not (0.0 <= inner_val_fraction < 0.5):
        raise ConfigContractError("splits.inner_val_fraction must be in [0, 0.5).")
    if gap_groups < 0:
        raise ConfigContractError("splits.gap_groups must be >= 0.")
    if cutoff not in VALID_CUTOFF:
        raise ConfigContractError(f"Unsupported splits.cutoff={cutoff!r}")
    dev_folds = [[float(a), float(b)] for a, b in splits_sec.get("dev_folds", [[0.55, 0.70], [0.70, 0.85], [0.85, 1.00]])]
    if not dev_folds:
        raise ConfigContractError("splits.dev_folds must contain at least one fold.")
    for tr_f, va_f in dev_folds:
        if not (0.0 < tr_f < va_f <= 1.0):
            raise ConfigContractError(f"Invalid dev fold fractions: [{tr_f}, {va_f}]")
    splits_cfg = SplitsConfig(
        final_fraction=final_fraction,
        dev_folds=dev_folds,
        inner_val_fraction=inner_val_fraction,
        gap_groups=gap_groups,
        cutoff=cutoff,
        exposure_status=str(splits_sec.get("exposure_status", "synthetic_same_author_locked")),
    )

    feat_sec = raw.get("features", {})
    _check_keys("features", feat_sec, FEATURES_KEYS)
    policy_raw = feat_sec.get("policy", "public_asof")
    try:
        feat_policy = FeaturePolicy(policy_raw)
    except ValueError as exc:
        raise ConfigContractError(f"Invalid features.policy={policy_raw!r}") from exc

    # Enforce strict Kaggle rules
    if ns == Namespace.KAGGLE_TRAIN_ONLY:
        if avail != AvailabilityPolicy.UNKNOWN:
            raise ConfigContractError(
                "KAGGLE_TRAIN_ONLY must declare data.label_availability='unknown'."
            )
        if feat_policy != FeaturePolicy.ROW_LOCAL:
            raise ConfigContractError(
                "KAGGLE_TRAIN_ONLY must declare features.policy='row_local' (no target lags/rolling)."
            )

    allowed_numeric = [str(c) for c in feat_sec.get("allowed_numeric", [])]
    categoricals = [str(c) for c in feat_sec.get("categoricals", ["series_id", "horizon_id"])]
    assert_predictor_allowlist_safe(allowed_numeric + categoricals)
    imputation = str(feat_sec.get("imputation", "fold_median"))
    clip_mode = str(feat_sec.get("clip", "fit_target_percentile_0p1_99p9_buffer10"))
    if imputation not in VALID_IMPUTATION:
        raise ConfigContractError(f"Invalid features.imputation={imputation!r}")
    if clip_mode not in VALID_CLIP:
        raise ConfigContractError(f"Invalid features.clip={clip_mode!r}")

    feat_cfg = FeaturesConfig(
        policy=feat_policy.value,
        allowed_numeric=allowed_numeric,
        categoricals=categoricals,
        include_origin_numeric=bool(feat_sec.get("include_origin_numeric", False)),
        imputation=imputation,
        clip=clip_mode,
        add_missing_indicators=bool(feat_sec.get("add_missing_indicators", False)),
    )

    models_sec = raw.get("models", {})
    _check_keys("models", models_sec, MODELS_KEYS)
    model_names = [str(m) for m in models_sec.get("names", ["zero", "mean", "ridge", "lgbm"])]
    unknown_models = set(model_names) - VALID_MODELS
    if unknown_models:
        raise ConfigContractError(f"Unsupported model name(s): {sorted(unknown_models)}")
    threads = int(models_sec.get("threads", 4))
    if threads < 1 or threads > 16:
        raise ConfigContractError(f"models.threads must be between 1 and 16, got {threads}")
    models_cfg = ModelsConfig(
        names=model_names,
        ridge=dict(models_sec.get("ridge", {"alpha": 1.0})),
        lgbm=dict(models_sec.get("lgbm", ModelsConfig().lgbm)),
        device=str(models_sec.get("device", "cpu")),
        threads=threads,
    )

    sel_sec = raw.get("selection", {})
    _check_keys("selection", sel_sec, SELECTION_KEYS)
    primary_metric = str(sel_sec.get("primary_metric", "raw_skill"))
    if primary_metric not in VALID_PRIMARY_METRICS:
        raise ConfigContractError(f"Invalid selection.primary_metric={primary_metric!r}")
    sel_cfg = SelectionConfig(
        primary_metric=primary_metric,
        tie_tolerance=float(sel_sec.get("tie_tolerance", 1e-6)),
        trial_budget=int(sel_sec.get("trial_budget", 1)),
    )

    inf_sec = raw.get("inference", {})
    _check_keys("inference", inf_sec, INFERENCE_KEYS)
    batch_sizes = [int(b) for b in inf_sec.get("batch_sizes", [4096, 16384])]
    if not batch_sizes or any(b <= 0 for b in batch_sizes):
        raise ConfigContractError("inference.batch_sizes must be positive integers.")
    inf_cfg = InferenceConfig(
        batch_sizes=batch_sizes,
        parity_atol=float(inf_sec.get("parity_atol", 1e-6)),
        parity_rtol=float(inf_sec.get("parity_rtol", 1e-5)),
        repeats=int(inf_sec.get("repeats", 3)),
        workload_rows=int(inf_sec.get("workload_rows", 50_000)),
        workload_features=int(inf_sec.get("workload_features", 86)),
    )

    bud_sec = raw.get("budget", {})
    _check_keys("budget", bud_sec, BUDGET_KEYS)
    bud_cfg = BudgetConfig(
        max_seconds=int(bud_sec.get("max_seconds", 600)),
        max_rows=int(bud_sec.get("max_rows", 100_000)),
        max_rss_mb=int(bud_sec.get("max_rss_mb", 2048)),
    )

    rights_sec = raw.get("rights", {})
    if rights_sec:
        _check_keys("rights", rights_sec, RIGHTS_KEYS)

    return ExperimentConfig(
        schema_version=schema_version,
        namespace=ns.value,
        dataset_id=dataset_id,
        seed=seed,
        raw_dir=raw_dir,
        label_availability=avail.value,
        observation_delay_ticks=obs_delay,
        label_delay_ticks=label_delay,
        synthetic=synth_cfg,
        public=public_cfg,
        kaggle=kaggle_cfg,
        splits=splits_cfg,
        features=feat_cfg,
        models=models_cfg,
        selection=sel_cfg,
        inference=inf_cfg,
        budget=bud_cfg,
        rights=dict(rights_sec),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigContractError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigContractError(f"Config file must parse to a YAML mapping: {cfg_path}")
    return validate_config_dict(raw)
