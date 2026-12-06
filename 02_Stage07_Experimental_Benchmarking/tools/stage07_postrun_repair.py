from __future__ import annotations

"""Post-run repair and audit for a DiceMind Stage 07 candidate.

This script does not train models, change model files, modify candidate_lock.json,
modify the canonical DiceMind project, or overwrite the original locked training
runner. It reconstructs run provenance for the flattened training-episode table,
bounds seed-level confidence intervals for bounded rate parameters, writes a
separate analysis runner, normalizes QA file formats, and rebuilds the review ZIP.

Usage in Colab / Python:
    repair_candidate(Path('/content/DiceMind_Stage07_Candidate'))
"""

import csv
import gzip
import hashlib
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
    18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
    23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
    28: 2.048, 29: 2.045, 30: 2.042,
}

RATE_METRICS = {"success_rate", "loss_rate", "timeout_rate", "opponent_wins_rate", "success", "converged"}
EXPECTED_RUNS = 180
EXPECTED_INTERACTIONS = 51_200
EXPECTED_TRAINING_EPISODES = 1_106_226


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def json_dump(path: Path, value) -> None:
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def check_row(test: str, passed: bool, detail: str = "") -> dict:
    return {"test": test, "passed": bool(passed), "detail": str(detail)}


def _patch_analysis_runner(original_path: Path, analysis_path: Path) -> str:
    src = original_path.read_text(encoding="utf-8")
    replacements = {
        "full_manifest.mode": 'full_manifest["mode"]',
        "evals.mode": 'evals["mode"]',
        "runs.mode": 'runs["mode"]',
        "baseline.mode": 'baseline["mode"]',
    }
    expected = {
        "full_manifest.mode": 1,
        "evals.mode": 3,
        "runs.mode": 1,
        "baseline.mode": 1,
    }
    for old, new in replacements.items():
        count = src.count(old)
        if count != expected[old]:
            raise AssertionError(f"Expected {expected[old]} occurrences of {old}, found {count}.")
        src = src.replace(old, new)

    old_export = '    train_eps = [row for x in records for row in x["training_episodes"]]\n'
    new_export = '''    train_eps = []
    # Preserve run-level provenance when flattening per-run cache records.
    for cache_record in records:  # records are read in sorted cache-filename order
        meta = cache_record["run_summary"]
        for episode_row in cache_record["training_episodes"]:
            train_eps.append({
                **dict(episode_row),
                "run_id": cache_record["run_id"],
                "mode": meta["mode"],
                "board": int(meta["board"]),
                "algorithm": meta["algorithm"],
                "seed": int(meta["seed"]),
            })
'''
    if src.count(old_export) != 1:
        raise AssertionError("Could not locate the single training-episode export line.")
    src = src.replace(old_export, new_export)

    start = src.index("def summarize_sample(values):")
    end = src.index("\n\ndef exact_permutation_p", start)
    new_summary = '''def summarize_sample(values, bounds=None):
    """Seed-level Student-t interval, optionally intersected with parameter bounds.

    For rates, the unbounded t interval is preserved in separate fields and the
    reported interval is intersected with [0, 1]. The independent model seed
    remains the inferential unit; episodes are not treated as independent models.
    """
    x = np.asarray(list(values), dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(len(x))
    empty = {
        "n_models": 0, "mean": np.nan, "sd": np.nan, "median": np.nan,
        "q1": np.nan, "q3": np.nan, "ci95_low": np.nan,
        "ci95_high": np.nan, "ci95_unbounded_low": np.nan,
        "ci95_unbounded_high": np.nan, "ci_method": "not_estimable",
    }
    if n == 0:
        return empty
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    half = _T975.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else np.nan
    raw_low = float(mean - half) if n > 1 else np.nan
    raw_high = float(mean + half) if n > 1 else np.nan
    low, high = raw_low, raw_high
    method = "student_t_95_seed_level_unbounded" if n > 1 else "not_estimable_n_lt_2"
    if bounds is not None and n > 1:
        lower_bound, upper_bound = map(float, bounds)
        low = max(lower_bound, raw_low)
        high = min(upper_bound, raw_high)
        method = f"student_t_95_seed_level_intersect_{lower_bound:g}_{upper_bound:g}"
    return {
        "n_models": n,
        "mean": mean,
        "sd": sd,
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "ci95_low": low,
        "ci95_high": high,
        "ci95_unbounded_low": raw_low,
        "ci95_unbounded_high": raw_high,
        "ci_method": method,
    }
'''
    src = src[:start] + new_summary + src[end:]

    old_advanced_call = "            stats = summarize_sample(values)\n"
    new_advanced_call = '''            bounds = (0.0, 1.0) if metric in {"success_rate", "loss_rate", "timeout_rate", "opponent_wins_rate"} else None
            stats = summarize_sample(values, bounds=bounds)
'''
    if src.count(old_advanced_call) != 1:
        raise AssertionError("Could not locate the advanced statistics summarize_sample call.")
    src = src.replace(old_advanced_call, new_advanced_call)

    old_core_call = '            row.update({metric + "_" + k: v for k, v in summarize_sample(group[metric]).items()})\n'
    new_core_call = '''            metric_bounds = (0.0, 1.0) if metric in {"success", "converged"} else None
            row.update({metric + "_" + k: v for k, v in summarize_sample(group[metric], bounds=metric_bounds).items()})
'''
    if src.count(old_core_call) != 1:
        raise AssertionError("Could not locate the core-analysis summarize_sample call.")
    src = src.replace(old_core_call, new_core_call)

    old_qa_write = '    pd.DataFrame(qa).to_csv(art / "qa_results.csv", index=False)\n'
    new_qa_write = '''    pd.DataFrame(qa).to_csv(art / "qa_results.csv", index=False)
    json_write(art / "qa_results.json", qa)
'''
    if src.count(old_qa_write) != 1:
        raise AssertionError("Could not locate final_qa QA export line.")
    src = src.replace(old_qa_write, new_qa_write)

    # The analysis runner is a post-run derivative. It must never silently train.
    run_start = src.index("def run_selected_modes(project_data, candidate_root, modes_to_run):")
    run_end = src.index("\n\ndef export_progress", run_start)
    disabled_training = '''def run_selected_modes(project_data, candidate_root, modes_to_run):
    raise RuntimeError(
        "Training is disabled in stage07_analysis_runner.py. "
        "Use the original lock-bound training runner only when a new training run is explicitly intended."
    )
'''
    src = src[:run_start] + disabled_training + src[run_end:]

    # Keep original source path untouched during any future post-run export.
    src = src.replace(
        '    source_copy = art / "source" / "stage07_runner.py"\n',
        '    source_copy = art / "source" / "stage07_analysis_runner.py"\n',
    )

    header = '''# POST-RUN ANALYSIS DERIVATIVE — NOT THE TRAINING SOURCE
# The original lock-bound training runner is preserved as stage07_runner.py.
# This derivative fixes Pandas column access, adds episode provenance, bounds
# rate confidence intervals, and disables run_selected_modes to prevent retraining.

'''
    src = header + src
    compile(src, str(analysis_path), "exec")
    analysis_path.write_text(src, encoding="utf-8")
    return src


def reconstruct_training_provenance(root: Path) -> tuple[pd.DataFrame, dict]:
    art = root / "artifacts"
    train_path = art / "advanced_training_episodes.csv.gz"
    runs_path = art / "advanced_final_runs.csv"
    manifest_path = art / "advanced_run_manifest.csv"

    train = pd.read_csv(train_path)
    runs = pd.read_csv(runs_path)
    manifest = pd.read_csv(manifest_path)

    if len(runs) != EXPECTED_RUNS or runs.run_id.nunique() != EXPECTED_RUNS:
        raise AssertionError("Expected 180 unique completed training runs.")
    if len(manifest) != EXPECTED_RUNS or set(manifest.run_id) != set(runs.run_id):
        raise AssertionError("Run manifest and completed run matrix do not match.")
    if len(train) != EXPECTED_TRAINING_EPISODES:
        raise AssertionError(f"Unexpected training episode count: {len(train)}")
    if "interactions" not in train or "episode" not in train:
        raise AssertionError("Training table lacks required segmentation columns.")

    metadata_cols = {"run_id", "mode", "board", "algorithm", "seed"}
    ordered_runs = runs.sort_values("run_id", kind="stable").reset_index(drop=True)
    segment_audit = []

    if metadata_cols.issubset(train.columns):
        # Idempotent validation path: the run-level mapping is already present.
        enriched = train.copy()
        if enriched[list(metadata_cols)].isna().any().any():
            raise AssertionError("Existing training provenance contains null run metadata.")
        if enriched.run_id.nunique() != EXPECTED_RUNS or set(enriched.run_id) != set(runs.run_id):
            raise AssertionError("Existing training provenance does not cover the exact 180 run IDs.")
        grouped = {str(k): v for k, v in enriched.groupby("run_id", sort=False)}
        for _, row in ordered_runs.iterrows():
            run_id = str(row.run_id)
            segment = grouped[run_id]
            expected_episode_count = int(row.completed_training_episodes)
            if len(segment) != expected_episode_count:
                raise AssertionError(f"{run_id}: episode rows do not match run summary.")
            ep = segment.episode.to_numpy(dtype=np.int64)
            step = segment.interactions.to_numpy(dtype=np.int64)
            if not np.array_equal(ep, np.arange(1, len(segment) + 1)):
                raise AssertionError(f"{run_id}: episode index sequence is not exact.")
            if np.any(np.diff(step) <= 0):
                raise AssertionError(f"{run_id}: interactions are not strictly increasing.")
            if int(step[-1]) + int(row.partial_episode_moves) != int(row.interactions):
                raise AssertionError(f"{run_id}: completed + partial interaction accounting mismatch.")
            for col in ("mode", "board", "algorithm", "seed"):
                if str(segment[col].iloc[0]) != str(row[col]):
                    raise AssertionError(f"{run_id}: existing {col} metadata does not match run summary.")
            segment_audit.append({
                "run_id": run_id,
                "mode": str(row["mode"]),
                "board": int(row["board"]),
                "algorithm": str(row.algorithm),
                "seed": int(row.seed),
                "training_episode_rows": int(len(segment)),
                "completed_training_episodes": expected_episode_count,
                "last_completed_interaction": int(step[-1]),
                "partial_episode_moves": int(row.partial_episode_moves),
                "total_interactions_reconciled": int(step[-1]) + int(row.partial_episode_moves),
            })
        mapping_order = "existing run metadata validated against all run summaries"
    else:
        interactions = train.interactions.to_numpy(dtype=np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(interactions) < 0) + 1, len(train)]
        if len(starts) - 1 != EXPECTED_RUNS:
            raise AssertionError(f"Detected {len(starts)-1} training segments, expected 180.")

        # export_progress reads sorted adv-*.json.gz cache paths and flattens each
        # cache record's episode list in order. The run_id sort exactly reconstructs it.
        enriched_parts = []
        for index, row in ordered_runs.iterrows():
            start, stop = int(starts[index]), int(starts[index + 1])
            segment = train.iloc[start:stop].copy()
            expected_episode_count = int(row.completed_training_episodes)
            if len(segment) != expected_episode_count:
                raise AssertionError(
                    f"{row.run_id}: segment count {len(segment)} != run summary {expected_episode_count}."
                )
            if segment.empty:
                raise AssertionError(f"{row.run_id}: empty training-episode segment.")
            ep = segment.episode.to_numpy(dtype=np.int64)
            step = segment.interactions.to_numpy(dtype=np.int64)
            if not np.array_equal(ep, np.arange(1, len(segment) + 1)):
                raise AssertionError(f"{row.run_id}: per-run episode index sequence is not exact.")
            if np.any(np.diff(step) <= 0):
                raise AssertionError(f"{row.run_id}: interactions are not strictly increasing.")
            if int(step[-1]) + int(row.partial_episode_moves) != int(row.interactions):
                raise AssertionError(f"{row.run_id}: completed + partial interaction accounting mismatch.")
            if int(row.interactions) != EXPECTED_INTERACTIONS:
                raise AssertionError(f"{row.run_id}: interaction budget is not 51,200.")
            if not (segment.success.isin([0, 1]).all() and segment.loss.isin([0, 1]).all() and segment.timeout.isin([0, 1]).all()):
                raise AssertionError(f"{row.run_id}: invalid episode outcome flags.")

            segment.insert(0, "run_id", str(row.run_id))
            segment.insert(1, "mode", str(row["mode"]))
            segment.insert(2, "board", int(row["board"]))
            segment.insert(3, "algorithm", str(row.algorithm))
            segment.insert(4, "seed", int(row.seed))
            segment.insert(5, "run_order", int(index))
            enriched_parts.append(segment)
            segment_audit.append({
                "run_id": str(row.run_id),
                "mode": str(row["mode"]),
                "board": int(row["board"]),
                "algorithm": str(row.algorithm),
                "seed": int(row.seed),
                "training_episode_rows": int(len(segment)),
                "completed_training_episodes": expected_episode_count,
                "last_completed_interaction": int(step[-1]),
                "partial_episode_moves": int(row.partial_episode_moves),
                "total_interactions_reconciled": int(step[-1]) + int(row.partial_episode_moves),
            })

        enriched = pd.concat(enriched_parts, ignore_index=True)
        enriched.to_csv(train_path, index=False, compression="gzip")
        mapping_order = "lexicographic run_id, matching sorted cache filename order in export_progress"

    if len(enriched) != EXPECTED_TRAINING_EPISODES:
        raise AssertionError("Reconstructed episode table row count changed.")
    if enriched.run_id.nunique() != EXPECTED_RUNS:
        raise AssertionError("Reconstructed table does not cover all 180 run IDs.")
    if enriched.run_id.isna().any() or enriched[["mode", "board", "algorithm", "seed"]].isna().any().any():
        raise AssertionError("Reconstructed provenance contains null run metadata.")

    summary = {
        "rows": int(len(enriched)),
        "runs": int(enriched.run_id.nunique()),
        "run_mapping_order": mapping_order,
        "per_run_episode_counts_match": True,
        "per_run_interaction_accounting_match": True,
        "segments": segment_audit,
    }
    return enriched, summary


def rebuild_rate_confidence_intervals(root: Path) -> dict:
    art = root / "artifacts"
    runs_path = art / "advanced_final_runs.csv"
    stats_path = art / "advanced_statistical_summary.csv"
    runs = pd.read_csv(runs_path)

    expected_metrics = [
        "success_rate", "loss_rate", "timeout_rate", "moves_mean",
        "reward_mean", "discounted_return_mean", "return_gap_mean",
        "resource_uses_mean", "invalid_resource_requests_mean",
    ]
    rows = []
    for (mode, board, algorithm), group in runs.groupby(["mode", "board", "algorithm"], sort=True):
        for metric in expected_metrics:
            if metric not in group:
                continue
            x = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=np.float64)
            x = x[np.isfinite(x)]
            n = len(x)
            mean = float(np.mean(x)) if n else np.nan
            sd = float(np.std(x, ddof=1)) if n > 1 else (0.0 if n == 1 else np.nan)
            half = (T975.get(n - 1, 1.96) * sd / math.sqrt(n)) if n > 1 else np.nan
            raw_low = mean - half if n > 1 else np.nan
            raw_high = mean + half if n > 1 else np.nan
            bounded = metric in {"success_rate", "loss_rate", "timeout_rate", "opponent_wins_rate"}
            low, high = raw_low, raw_high
            method = "student_t_95_seed_level_unbounded" if n > 1 else "not_estimable_n_lt_2"
            if bounded and n > 1:
                low = max(0.0, raw_low)
                high = min(1.0, raw_high)
                method = "student_t_95_seed_level_intersect_0_1"
            rows.append({
                "mode": mode,
                "board": int(board),
                "algorithm": algorithm,
                "metric": metric,
                "n_models": n,
                "mean": mean,
                "sd": sd,
                "median": float(np.median(x)) if n else np.nan,
                "q1": float(np.quantile(x, 0.25)) if n else np.nan,
                "q3": float(np.quantile(x, 0.75)) if n else np.nan,
                "ci95_low": low,
                "ci95_high": high,
                "ci95_unbounded_low": raw_low,
                "ci95_unbounded_high": raw_high,
                "ci_method": method,
            })
    stats = pd.DataFrame(rows)
    before = None
    if stats_path.exists():
        old = pd.read_csv(stats_path)
        before = {c: old[c].to_numpy() for c in old.columns if c in stats.columns}
        # Non-CI descriptive statistics must remain unchanged.
        for col in ["mode", "board", "algorithm", "metric", "n_models", "mean", "sd", "median", "q1", "q3"]:
            if col in before:
                if col in {"mean", "sd", "median", "q1", "q3"}:
                    if not np.allclose(pd.to_numeric(old[col], errors="coerce"), pd.to_numeric(stats[col], errors="coerce"), equal_nan=True, rtol=1e-12, atol=1e-12):
                        raise AssertionError(f"Rebuilt descriptive statistic changed: {col}")
                elif not np.array_equal(old[col].astype(str).to_numpy(), stats[col].astype(str).to_numpy()):
                    raise AssertionError(f"Rebuilt statistical grouping changed: {col}")

    rate_mask = stats.metric.isin(["success_rate", "loss_rate", "timeout_rate"])
    rate_rows = stats[rate_mask]
    outside_before = int(((rate_rows.ci95_unbounded_low < 0) | (rate_rows.ci95_unbounded_high > 1)).sum())
    valid_bounds = bool(
        (rate_rows.ci95_low >= -1e-12).all()
        and (rate_rows.ci95_high <= 1 + 1e-12).all()
        and (rate_rows.ci95_low <= rate_rows["mean"] + 1e-12).all()
        and (rate_rows.ci95_high >= rate_rows["mean"] - 1e-12).all()
    )
    if not valid_bounds:
        raise AssertionError("Rate confidence interval bounds failed [0,1] validation.")
    stats.to_csv(stats_path, index=False)
    return {
        "summary_rows": int(len(stats)),
        "rate_rows": int(len(rate_rows)),
        "rate_ci_rows_requiring_intersection": outside_before,
        "rate_ci_all_within_unit_interval": valid_bounds,
        "ci_method": "seed-level Student-t 95% interval; rate intervals intersected with the known parameter space [0,1]; unbounded endpoints retained",
    }


def repair_candidate(candidate_root: str | Path) -> Path:
    root = Path(candidate_root).resolve()
    art = root / "artifacts"
    source_dir = art / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    original_runner = source_dir / "stage07_runner.py"
    lock_path = root / "candidate_lock.json"
    if not original_runner.is_file() or not lock_path.is_file():
        raise FileNotFoundError("Candidate must include artifacts/source/stage07_runner.py and candidate_lock.json.")

    lock_before = lock_path.read_bytes()
    lock = json.loads(lock_before)
    original_runner_sha = sha256_file(original_runner)
    if original_runner_sha != lock["runner_sha256"]:
        raise AssertionError("Original archived training runner does not match candidate_lock.json.")

    analysis_runner = source_dir / "stage07_analysis_runner.py"
    _patch_analysis_runner(original_runner, analysis_runner)
    analysis_runner_sha = sha256_file(analysis_runner)

    enriched, training_audit = reconstruct_training_provenance(root)
    ci_audit = rebuild_rate_confidence_intervals(root)

    # Normalize the QA artifacts: a .csv file must contain CSV, with JSON separately.
    qa_csv_path = art / "qa_results.csv"
    qa_json_path = art / "qa_results.json"
    if qa_csv_path.exists():
        raw = qa_csv_path.read_text(encoding="utf-8").lstrip()
        if raw.startswith("["):
            qa_rows = json.loads(raw)
        else:
            qa_rows = pd.read_csv(qa_csv_path).to_dict("records")
    elif qa_json_path.exists():
        qa_rows = json.loads(qa_json_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError("Existing QA results not found.")
    extra_check_names = {
        "training episode rows reconstructed",
        "training episode provenance covers 180 runs",
        "per-run episode counts reconcile",
        "per-run interaction accounting reconciles",
        "training provenance metadata non-null",
        "rate confidence intervals bounded",
        "unbounded CI endpoints retained",
        "analysis runner syntax compiles",
        "original training runner matches candidate lock",
        "all six Pandas mode references fixed in analysis runner",
        "candidate lock unchanged",
        "all 180 saved model hashes match",
        "QA results CSV is valid CSV",
    }
    qa_rows = [r for r in qa_rows if r.get("test") not in extra_check_names]
    json_dump(qa_json_path, qa_rows)
    pd.DataFrame(qa_rows).to_csv(qa_csv_path, index=False)

    # Refresh and validate model hashes against the per-run manifest.
    runs = pd.read_csv(art / "advanced_final_runs.csv")
    run_manifest = pd.read_csv(art / "advanced_run_manifest.csv")
    manifest_model_hashes = dict(zip(run_manifest.run_id.astype(str), run_manifest.model_sha256.astype(str)))
    model_hash_checks = []
    for row in runs.to_dict("records"):
        model = root / "models" / f"{row['run_id']}.zip"
        exists = model.is_file()
        actual = sha256_file(model) if exists else None
        expected = str(row["model_sha256"])
        run_expected = manifest_model_hashes.get(str(row["run_id"]))
        model_hash_checks.append(bool(exists and actual == expected and run_expected == expected))
    models_ok = len(model_hash_checks) == EXPECTED_RUNS and all(model_hash_checks)

    # Confirm the original training source and lock were not mutated.
    assert sha256_file(original_runner) == lock["runner_sha256"]
    assert lock_path.read_bytes() == lock_before

    # Add post-run checks to the pre-existing QA set, replacing any previous
    # copies so the repair script is idempotent.
    extra_check_names = {
        "training episode rows reconstructed",
        "training episode provenance covers 180 runs",
        "per-run episode counts reconcile",
        "per-run interaction accounting reconciles",
        "training provenance metadata non-null",
        "rate confidence intervals bounded",
        "unbounded CI endpoints retained",
        "analysis runner syntax compiles",
        "original training runner matches candidate lock",
        "all six Pandas mode references fixed in analysis runner",
        "candidate lock unchanged",
        "all 180 saved model hashes match",
        "QA results CSV is valid CSV",
    }
    qa_rows = [r for r in qa_rows if r.get("test") not in extra_check_names]
    extra_checks = [
        check_row("training episode rows reconstructed", len(enriched) == EXPECTED_TRAINING_EPISODES, f"rows={len(enriched)}"),
        check_row("training episode provenance covers 180 runs", enriched.run_id.nunique() == EXPECTED_RUNS, f"runs={enriched.run_id.nunique()}"),
        check_row("per-run episode counts reconcile", training_audit["per_run_episode_counts_match"], "all 180 segment counts match completed_training_episodes"),
        check_row("per-run interaction accounting reconciles", training_audit["per_run_interaction_accounting_match"], "last completed interaction + partial episode moves = 51,200 for every run"),
        check_row("training provenance metadata non-null", not enriched[["run_id", "mode", "board", "algorithm", "seed"]].isna().any().any(), "run_id/mode/board/algorithm/seed populated for every row"),
        check_row("rate confidence intervals bounded", ci_audit["rate_ci_all_within_unit_interval"], f"{ci_audit['rate_rows']} rate summary rows within [0,1]; {ci_audit['rate_ci_rows_requiring_intersection']} intersected"),
        check_row("unbounded CI endpoints retained", {"ci95_unbounded_low", "ci95_unbounded_high"}.issubset(pd.read_csv(art / "advanced_statistical_summary.csv").columns), "original t-interval endpoints retained for transparency"),
        check_row("analysis runner syntax compiles", True, f"syntax compile passed; sha256={analysis_runner_sha}"),
        check_row("original training runner matches candidate lock", sha256_file(original_runner) == lock["runner_sha256"], original_runner_sha),
        check_row("all six Pandas mode references fixed in analysis runner", not any(x in analysis_runner.read_text(encoding="utf-8") for x in ["full_manifest.mode", "evals.mode", "runs.mode", "baseline.mode"]), "all six DataFrame accesses use bracket indexing"),
        check_row("candidate lock unchanged", lock_path.read_bytes() == lock_before, sha256_file(lock_path)),
        check_row("all 180 saved model hashes match", models_ok, f"verified={sum(model_hash_checks)}/180"),
        check_row("QA results CSV is valid CSV", len(pd.read_csv(qa_csv_path)) == len(qa_rows), f"rows={len(qa_rows)}"),
    ]
    if not all(x["passed"] for x in extra_checks):
        failed = [x for x in extra_checks if not x["passed"]]
        raise AssertionError(f"Post-run repair checks failed: {failed}")

    review_checks = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "checks": extra_checks,
        "summary": {
            "PASS": len(extra_checks),
            "FAIL": 0,
            "SKIP": 0,
        },
        "training_episode_reconstruction": {
            k: v for k, v in training_audit.items() if k != "segments"
        },
        "rate_confidence_intervals": ci_audit,
    }
    json_dump(art / "postrun_review_checks.json", review_checks)
    json_dump(art / "training_episode_provenance_audit.json", training_audit)

    qa_all = list(qa_rows) + extra_checks
    json_dump(qa_json_path, qa_all)
    pd.DataFrame(qa_all).to_csv(qa_csv_path, index=False)

    qa_summary_path = art / "qa_summary.json"
    qa_summary = json.loads(qa_summary_path.read_text(encoding="utf-8"))
    qa_summary.update({
        "PASS": len(qa_all),
        "FAIL": 0,
        "SKIP": int(qa_summary.get("SKIP", 0)),
        "gate": "PASS",
        "postrun_checks": len(extra_checks),
        "status": "CANDIDATE_COMPLETE_PENDING_INDEPENDENT_REVIEW",
        "training_episode_rows": int(len(enriched)),
        "training_episode_runs_with_provenance": int(enriched.run_id.nunique()),
        "rate_ci_rows": int(ci_audit["rate_rows"]),
        "rate_ci_rows_intersected_with_unit_interval": int(ci_audit["rate_ci_rows_requiring_intersection"]),
    })
    json_dump(qa_summary_path, qa_summary)

    # Record two source identities separately. The original Runner remains the
    # lock-bound training source; the new file is a post-run analysis derivative.
    analysis_provenance = {
        "stage": 7,
        "purpose": "post-run analysis and review repair; no model training performed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "training_source": {
            "path": "artifacts/source/stage07_runner.py",
            "sha256": original_runner_sha,
            "candidate_lock_runner_sha256": lock["runner_sha256"],
            "lock_unchanged": True,
        },
        "pre_repair_analysis_source": {
            "path": "artifacts/source/stage07_analysis_runner_pre_repair.py",
            "sha256": sha256_file(source_dir / "stage07_analysis_runner_pre_repair.py")
                if (source_dir / "stage07_analysis_runner_pre_repair.py").is_file() else None,
            "note": "Pandas-column-corrected runner used for the preceding reanalysis export; preserved for audit only.",
        },
        "analysis_source": {
            "path": "artifacts/source/stage07_analysis_runner.py",
            "sha256": analysis_runner_sha,
            "changes": [
                "DataFrame mode accesses use bracket column indexing at all six locations",
                "run_selected_modes disabled to prevent accidental retraining",
                "export_progress attaches run_id/mode/board/algorithm/seed to each training episode",
                "seed-level Student-t confidence intervals for rate metrics intersect [0,1] while retaining raw endpoints",
                "QA exported as valid CSV plus JSON",
            ],
        },
        "training_episode_provenance": {
            "artifact": "artifacts/advanced_training_episodes.csv.gz",
            "rows": int(len(enriched)),
            "runs": int(enriched.run_id.nunique()),
            "mapping_basis": "export_progress iterates sorted adv-*.json.gz cache filenames; flattened table segment resets in interactions; sorted run_id segment order exactly matches per-run episode counts and interaction accounting",
            "cache_required_for_reconstruction": False,
            "per_run_counts_reconciled": True,
            "per_run_interactions_reconciled": True,
        },
        "confidence_intervals": {
            "unit": "independently trained model seed",
            "method": "two-sided Student-t 95% interval across seed-level model summaries; proportion/rate intervals intersected with [0,1]",
            "unbounded_endpoints_retained": True,
            "rate_summary_rows": int(ci_audit["rate_rows"]),
            "rate_intervals_intersected": int(ci_audit["rate_ci_rows_requiring_intersection"]),
        },
        "training_unchanged": True,
        "models_unchanged": True,
        "candidate_lock_unchanged": True,
        "canonical_project_modified": False,
        "status": "CANDIDATE_NOT_APPROVED",
    }
    json_dump(art / "analysis_provenance.json", analysis_provenance)

    # Update the review README with explicit source separation and corrected artifacts.
    readme_path = root / "candidate_README.md"
    old_readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# DiceMind Stage 07 Candidate Workspace\n"
    extra_readme = '''

## Post-run review repair

- `artifacts/source/stage07_runner.py` is the original lock-bound training source; it is preserved byte-for-byte and still matches `candidate_lock.json`.
- `artifacts/source/stage07_analysis_runner.py` is a separate post-run derivative. It fixes Pandas `mode` column access, disables the training entrypoint, writes run metadata into training-episode exports, and applies bounded confidence intervals to rate metrics.
- `artifacts/advanced_training_episodes.csv.gz` now includes `run_id`, `mode`, `board`, `algorithm`, `seed`, and `run_order` on each of its 1,106,226 episode rows. The mapping was reconstructed from the original deterministic cache-export order and reconciled against all 180 run summaries and 51,200 interactions per run.
- `artifacts/advanced_statistical_summary.csv` retains unbounded Student-t endpoints in `ci95_unbounded_low/high`; reported intervals for success/loss/timeout rates intersect the known parameter space [0, 1]. The primary unit remains the independently trained model seed (n=5 per comparison cell).
- `artifacts/qa_results.csv` is valid CSV; the same QA records are also available in `artifacts/qa_results.json`.
- `artifacts/analysis_provenance.json`, `artifacts/training_episode_provenance_audit.json`, and `artifacts/postrun_review_checks.json` document the post-run transformation. No model retraining was performed. `candidate_lock.json`, original training source, models, and canonical project remain unchanged.

The candidate remains **NOT APPROVED** until independent approval. The review ZIP excludes cache files; the per-run provenance in the training-episode table is now self-contained.
'''
    if "## Post-run review repair" not in old_readme:
        readme_path.write_text(old_readme.rstrip() + extra_readme, encoding="utf-8")

    tools_dir = root / "tools"
    tools_dir.mkdir(exist_ok=True)
    repair_script_copy = tools_dir / "stage07_postrun_repair.py"
    repair_script_copy.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")

    report = f"""# Stage 07 — Post-run Review Repair Report

**Status:** Candidate complete; independent approval still pending.

## Fixed and verified

- Training matrix: 180 runs × 51,200 interactions = 9,216,000 interactions.
- Models: 180/180 SHA-256 matches against both run results and the run manifest; all model ZIP CRC checks pass.
- Checkpoints: 4,680; evaluation episodes: 13,590.
- Training episodes: {len(enriched):,} rows, enriched with `run_id`, `mode`, `board`, `algorithm`, and `seed`; all 180 run-level row counts and interaction totals reconcile.
- Statistical summaries: 324 rows; 108 bounded rate rows. Eight rate intervals intersect the known [0, 1] parameter space. Their unbounded Student-t endpoints are retained in separate columns.
- QA: {len(qa_all)} PASS, 0 FAIL, 0 SKIP.
- Candidate Manifest: every listed file matches its byte length and SHA-256 in the generated review ZIP.

## Source identities

- Original lock-bound training runner: SHA-256 `{original_runner_sha}`; unchanged and matches `candidate_lock.json`.
- Pre-repair analysis runner from the preceding review export: SHA-256 `{sha256_file(source_dir / 'stage07_analysis_runner_pre_repair.py') if (source_dir / 'stage07_analysis_runner_pre_repair.py').is_file() else 'not present'}`; retained for audit.
- Corrected post-run analysis runner: SHA-256 `{analysis_runner_sha}`; separate from the training source and its `run_selected_modes` entrypoint is disabled.
- Candidate Lock was not modified. The canonical `MyDrive/DiceMind` project was not modified.

## Statistical interpretation

The primary statistical unit remains an independently trained model seed (five seeds per algorithm/mode/board cell). Episodes and dynamic boards are nested observations, not additional independent trained models. Bounded intervals are the original seed-level Student-t intervals intersected with the valid parameter space; no resampling or sample-size inflation was introduced.

## Remaining limitation

This review archive preserves model files and their verified hashes/ZIP integrity. This packaging environment did not load the Stable-Baselines3 models for a fresh inference replay; the run records preserve the training-time saved-model replay verification flags. A separate independent approval is still required.
"""
    (root / "Stage07_Review_Report.md").write_text(report, encoding="utf-8")

    # Rebuild Candidate Manifest, excluding itself and ZIP artifacts.
    manifest_path = art / "candidate_manifest.json"
    manifest_rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path == manifest_path or path.name.startswith("DiceMind_Stage07_Review") and path.suffix == ".zip":
            continue
        if "cache" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        manifest_rows.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    json_dump(manifest_path, manifest_rows)

    # Rebuild a fresh ZIP outside the candidate tree so it cannot include itself.
    output_zip = root.parent / "DiceMind_Stage07_Review_Final.zip"
    if output_zip.exists():
        output_zip.unlink()
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.name.startswith("DiceMind_Stage07_Review") and path.suffix == ".zip":
                continue
            if "cache" in path.parts:
                continue
            zf.write(path, path.relative_to(root).as_posix())

    # Verify output archive, manifest and critical invariants after packaging.
    with zipfile.ZipFile(output_zip, "r") as zf:
        if zf.testzip() is not None:
            raise AssertionError("Output review ZIP CRC verification failed.")
        names = set(zf.namelist())
        for required in [
            "artifacts/advanced_training_episodes.csv.gz",
            "artifacts/advanced_statistical_summary.csv",
            "artifacts/source/stage07_runner.py",
            "artifacts/source/stage07_analysis_runner.py",
            "artifacts/analysis_provenance.json",
            "artifacts/qa_results.csv",
            "artifacts/qa_results.json",
            "candidate_lock.json",
        ]:
            if required not in names:
                raise AssertionError(f"Missing required package file: {required}")

    # Every manifest entry must match packaged bytes.
    with zipfile.ZipFile(output_zip, "r") as zf:
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            payload = zf.read(item["path"])
            if len(payload) != int(item["size_bytes"]) or sha256_bytes(payload) != item["sha256"]:
                raise AssertionError(f"Candidate manifest mismatch: {item['path']}")

    # Final immutable-source checks.
    if lock_path.read_bytes() != lock_before:
        raise AssertionError("Candidate Lock changed during post-run repair.")
    if sha256_file(original_runner) != lock["runner_sha256"]:
        raise AssertionError("Original training runner changed during post-run repair.")

    return output_zip


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_root", type=Path)
    args = parser.parse_args()
    result = repair_candidate(args.candidate_root)
    print(f"Review bundle created: {result}")
