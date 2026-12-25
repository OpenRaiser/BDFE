"""Unified Stage-1 (CPU) + Stage-2 (GPU/Vina) prediction scorer.

Fixes audited scoring issues:
- Immutable first-attempt deduplication keyed by (model, task_id, variant, target_id, sample_idx).
- Explicit `stage1_pass` on every scored row for Local->Global progression reporting.
- Subset-aware summaries (`subset_aware=True` when running partial / Track AT sets).
- Clean separation between Stage-1 CPU gates and optional Stage-2 neural/docking oracles.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..schema import DATASET_VERSION, EVALUATOR_VERSION
from .gates import evaluate_stage1, extract_json_object
from .metrics import aggregate_bdfe_score, compute_local_to_global_progression, compute_task_pass_at_k


def _load_jsonl_map(path: Path, key_field: str = "target_id") -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[str(obj[key_field])] = obj
    return out


def load_targets_and_refs(data_dir: Path, task_ids: List[str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    pub: Dict[str, Dict[str, Any]] = {}
    priv: Dict[str, Dict[str, Any]] = {}
    for tid in task_ids:
        pub.update(_load_jsonl_map(data_dir / "main" / f"{tid}_public.jsonl"))
        priv.update(_load_jsonl_map(data_dir / "private" / f"{tid}_private.jsonl"))
    return pub, priv


def score_predictions_file(
    pred_path: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    stage: str = "1",
    subset_aware: bool = False,
    oracle_replay: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score a JSONL predictions file and write normalized `scored.jsonl` + `summary.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: List[Dict[str, Any]] = []
    seen_keys = set()

    with pred_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # Immutable strict first-attempt deduplication including model identity
            dedup_key = (
                str(row.get("model", "unknown")),
                str(row["task_id"]),
                str(row.get("variant", "main")),
                str(row["target_id"]),
                int(row.get("sample_idx", 0)),
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            raw_rows.append(row)

    task_ids = sorted({str(r["task_id"]) for r in raw_rows})
    pub_map, priv_map = load_targets_and_refs(data_dir, task_ids)

    scored_rows: List[Dict[str, Any]] = []
    for row in raw_rows:
        tid = str(row["task_id"])
        target_id = str(row["target_id"])
        sidx = int(row.get("sample_idx", 0))
        api_ok = bool(row.get("ok", True))

        rec: Dict[str, Any] = {
            "dataset_version": DATASET_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "track": row.get("track", "A0"),
            "model": row.get("model", "unknown"),
            "task_id": tid,
            "target_id": target_id,
            "variant": row.get("variant", "main"),
            "sample_idx": sidx,
            "api_ok": api_ok,
            "parseable": False,
            "stage1_pass": False,
            "stage2_required": tid not in ("M3", "M4", "M8b"),
            "stage2_status": "skipped",
            "strict_pass": False,
            "failure_category": None,
        }

        if not api_ok:
            rec["failure_category"] = row.get("error_category") or "api_error"
            scored_rows.append(rec)
            continue

        submission = row.get("submission")
        if submission is None:
            submission, parse_err = extract_json_object(str(row.get("text", "")))
        else:
            parse_err = None if isinstance(submission, dict) else "submission_not_dict"

        if parse_err or submission is None:
            rec["failure_category"] = parse_err or "parse_failed"
            scored_rows.append(rec)
            continue

        rec["parseable"] = True
        s1 = evaluate_stage1(tid, pub_map.get(target_id, {}), submission, priv_map.get(target_id))
        rec["stage1_pass"] = bool(s1["stage1_pass"])
        rec["stage2_required"] = bool(s1["stage2_required"])
        rec["failure_category"] = s1.get("failure_category")
        if "metrics" in s1:
            rec["stage1_metrics"] = s1["metrics"]

        if not rec["stage1_pass"]:
            rec["strict_pass"] = False
            rec["stage2_status"] = "failed_stage1"
        elif not rec["stage2_required"]:
            rec["strict_pass"] = bool(s1["strict_pass"]) if s1["strict_pass"] is not None else False
            rec["stage2_status"] = "cpu_complete"
        else:
            # Stage-2 evaluation (replay fixture or live oracle hook)
            rkey = (target_id, sidx)
            if oracle_replay is not None and rkey in oracle_replay:
                ov = oracle_replay[rkey]
                rec["stage2_status"] = "replayed"
                rec["strict_pass"] = bool(ov.get("strict_pass", False))
                rec["failure_category"] = ov.get("failure_category")
                if "metrics" in ov:
                    rec["stage2_metrics"] = ov["metrics"]
            elif stage == "1":
                rec["stage2_status"] = "pending_stage2"
                rec["strict_pass"] = False
            else:
                rec["stage2_status"] = "oracle_unavailable"
                rec["strict_pass"] = False
                rec["failure_category"] = "stage2_gpu_oracle_required"

        scored_rows.append(rec)

    scored_path = out_dir / "scored.jsonl"
    with scored_path.open("w", encoding="utf-8") as fh:
        for r in scored_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    t1 = compute_task_pass_at_k(scored_rows, k=1, subset_aware=subset_aware)
    t4 = compute_task_pass_at_k(scored_rows, k=4, subset_aware=subset_aware)
    summary = {
        "dataset_version": DATASET_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "n_records": len(scored_rows),
        "subset_aware": subset_aware,
        "stage": stage,
        "pass_at_1": aggregate_bdfe_score(t1, k=1),
        "pass_at_4": aggregate_bdfe_score(t4, k=4),
        "per_task_p1": t1,
        "per_task_p4": t4,
        "local_to_global_p1": compute_local_to_global_progression(t1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
