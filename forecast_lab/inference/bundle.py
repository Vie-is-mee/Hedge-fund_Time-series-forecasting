"""Safe reproducible model artifact bundle serialization (zero pickle).

Bundle directory contents:
- manifest.json         (namespace, dataset/split/config hashes, model & preprocessor digests)
- preprocessor.json     (FoldPreprocessorArtifact with SHA-256 verification)
- clip_policy.json      (ClipArtifact with SHA-256 verification)
- feature_manifest.json (exact ordered numeric/categorical feature contract)
- model files           (model.txt for LightGBM, ridge_model.json + ridge_weights.npz, etc.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forecast_lab.contracts import (
    PredictContractError,
    SchemaContractError,
    assert_same_namespace,
    atomic_write_json,
    safe_resolve_under,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from forecast_lab.features.preprocessor import ClipArtifact, FoldPreprocessorArtifact
from forecast_lab.models.adapters import BaseModelAdapter, load_model_adapter

BUNDLE_SCHEMA_VERSION = "2.0"


@dataclass
class LoadedModelBundle:
    bundle_dir: Path
    manifest: dict[str, Any]
    preprocessor: FoldPreprocessorArtifact
    clip_policy: ClipArtifact
    model: BaseModelAdapter
    bundle_sha256: str


def save_model_bundle(
    bundle_dir: str | Path,
    *,
    model: BaseModelAdapter,
    preprocessor: FoldPreprocessorArtifact,
    clip_policy: ClipArtifact,
    namespace: str,
    dataset_id: str,
    dataset_manifest_sha: str,
    split_sha: str,
    config_sha: str,
    config_resolved: dict[str, Any],
    metrics_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save model, fold-local preprocessor, clip policy, and verified manifest safely."""
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)

    prep_path = preprocessor.save_json(out / "preprocessor.json")
    clip_path = atomic_write_json(out / "clip_policy.json", clip_policy.to_dict())
    feat_manifest_path = atomic_write_json(
        out / "feature_manifest.json",
        {
            "numeric_cols": preprocessor.numeric_cols,
            "categorical_cols": preprocessor.categorical_cols,
            "feature_order": preprocessor.feature_order,
            "cat_feature_indices": preprocessor.cat_feature_indices,
            "imputation_policy": preprocessor.imputation_policy,
            "add_missing_indicators": preprocessor.add_missing_indicators,
            "include_origin_numeric": preprocessor.include_origin_numeric,
        },
    )
    cfg_path = atomic_write_json(out / "config_resolved.json", config_resolved)
    metrics_path = atomic_write_json(out / "metrics_ref.json", metrics_ref or {})

    model_meta = model.save(out)

    file_digests: dict[str, str] = {
        "preprocessor.json": sha256_file(prep_path),
        "clip_policy.json": sha256_file(clip_path),
        "feature_manifest.json": sha256_file(feat_manifest_path),
        "config_resolved.json": sha256_file(cfg_path),
        "metrics_ref.json": sha256_file(metrics_path),
        model_meta["model_file"]: model_meta["model_sha256"],
    }
    if "weights_file" in model_meta:
        file_digests[model_meta["weights_file"]] = model_meta["weights_sha256"]

    manifest_body = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_utc": utc_now_iso(),
        "namespace": namespace,
        "dataset_id": dataset_id,
        "dataset_manifest_sha": dataset_manifest_sha,
        "split_sha": split_sha,
        "config_sha": config_sha,
        "train_ids_sha": preprocessor.train_ids_sha,
        "model_meta": model_meta,
        "file_digests": file_digests,
    }
    manifest_body["bundle_sha256"] = sha256_json(
        {k: v for k, v in manifest_body.items() if k != "created_utc"}
    )
    atomic_write_json(out / "manifest.json", manifest_body)
    return manifest_body


def load_model_bundle(
    bundle_dir: str | Path,
    *,
    expected_namespace: str | None = None,
) -> LoadedModelBundle:
    """Load and cryptographically verify every file inside a model bundle."""
    bdir = Path(bundle_dir)
    m_path = bdir / "manifest.json"
    if not m_path.exists():
        raise PredictContractError(f"Model bundle manifest missing: {m_path}")

    with m_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if expected_namespace is not None:
        assert_same_namespace(expected_namespace, manifest.get("namespace", ""), "load_model_bundle")

    stored_bundle_sha = manifest.get("bundle_sha256", "")
    computed_bundle_sha = sha256_json(
        {k: v for k, v in manifest.items() if k not in {"created_utc", "bundle_sha256"}}
    )
    if stored_bundle_sha != computed_bundle_sha:
        raise PredictContractError(
            f"Bundle manifest SHA-256 mismatch: expected {stored_bundle_sha}, got {computed_bundle_sha}."
        )

    # Verify every listed file safely under bundle_dir
    for rel_name, expected_sha in manifest.get("file_digests", {}).items():
        fpath = safe_resolve_under(bdir, rel_name)
        if not fpath.exists():
            raise PredictContractError(f"Bundle file missing: {rel_name}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise PredictContractError(
                f"Bundle integrity check failed for '{rel_name}': expected {expected_sha}, got {actual_sha}."
            )

    prep = FoldPreprocessorArtifact.load_json(bdir / "preprocessor.json")
    assert_same_namespace(manifest["namespace"], prep.namespace, "bundle preprocessor")

    with (bdir / "clip_policy.json").open("r", encoding="utf-8") as fh:
        clip = ClipArtifact.from_dict(json.load(fh))

    model_meta = manifest["model_meta"]
    safe_resolve_under(bdir, model_meta["model_file"])
    if "weights_file" in model_meta:
        safe_resolve_under(bdir, model_meta["weights_file"])
    model = load_model_adapter(bdir, model_meta)

    return LoadedModelBundle(
        bundle_dir=bdir,
        manifest=manifest,
        preprocessor=prep,
        clip_policy=clip,
        model=model,
        bundle_sha256=stored_bundle_sha,
    )
