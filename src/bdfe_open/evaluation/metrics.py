"""Official BDFE-v3.1 chance-corrected metrics, 508-cluster bootstrap, and Local->Global progression."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..schema import (
    NINE_CELLS,
    PROGRESSION_LEVELS,
    RANDOM_BASELINES,
    SLICE_GROUPS,
    TASK_ORDER,
    TASKS,
)


def chance_correct(raw_rate: float, random_rate: float) -> float:
    """Official chance correction c_t^(K) = max(0, (p - r) / (1 - r))."""
    if random_rate >= 1.0:
        return 0.0
    return max(0.0, (raw_rate - random_rate) / (1.0 - random_rate))


def compute_task_pass_at_k(
    records: Iterable[Dict[str, Any]],
    k: int = 1,
    expected_targets_by_task: Optional[Dict[str, int]] = None,
    subset_aware: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-task raw Pass@K, Stage-1 Pass@K, and chance-corrected score.

    Fixes two audited defects:
    - Subset-aware mode (`subset_aware=True`) computes valid Pass@K on partial/AT runs instead of null.
    - Explicit coverage tracking prevents unsupported Pass@4 values from being emitted when K<4.
    """
    by_task_target: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("variant", "main") != "main":
            continue
        idx = int(r.get("sample_idx", 0))
        if idx < k:
            by_task_target[r["task_id"]][r["target_id"]].append(r)

    out: Dict[str, Dict[str, Any]] = {}
    for tid in TASK_ORDER:
        tmap = by_task_target.get(tid, {})
        if not tmap:
            continue
        n_obs = len(tmap)
        n_exp = (expected_targets_by_task or {}).get(tid, TASKS[tid].n_targets)
        denom = n_obs if subset_aware else n_exp

        # Check whether every observed target actually has k samples for k>1
        min_samples = min((len(rows) for rows in tmap.values()), default=0)
        k_complete = (n_obs >= denom) and (min_samples >= k if k > 1 else True)

        s1_pass = 0
        strict_pass = 0
        for rows in tmap.values():
            if any(bool(x.get("stage1_pass")) for x in rows):
                s1_pass += 1
            if any(bool(x.get("strict_pass")) for x in rows):
                strict_pass += 1

        raw_s1 = round(s1_pass / denom, 4) if denom else 0.0
        raw_strict = round(strict_pass / denom, 4) if denom else 0.0
        rand_r = RANDOM_BASELINES[tid][4 if k >= 4 else 1]
        corr = round(chance_correct(raw_strict, rand_r), 4)

        out[tid] = {
            "task_id": tid,
            "n_observed": n_obs,
            "n_denom": denom,
            "k": k,
            "k_complete": k_complete,
            "stage1_passed": s1_pass,
            "strict_passed": strict_pass,
            "stage1_rate": raw_s1,
            "raw_pass_rate": raw_strict,
            "corrected_score": corr,
        }
    return out


def aggregate_bdfe_score(task_stats: Dict[str, Dict[str, Any]], k: int = 1) -> Dict[str, Any]:
    """Compute official 9-cell equal-weighted BDFE@K and all operational slices (in %)."""
    full_13 = all(t in task_stats for t in TASK_ORDER)
    k_ok = full_13 and all(task_stats[t]["k_complete"] for t in TASK_ORDER)

    cell_vals: List[float] = []
    for cell_name, tids in NINE_CELLS.items():
        present = [task_stats[t]["corrected_score"] for t in tids if t in task_stats]
        if present:
            cell_vals.append(sum(present) / len(present))
    bdfe_9cell = (sum(cell_vals) / len(NINE_CELLS)) * 100.0 if full_13 else None

    task_eq_13 = (
        (sum(task_stats[t]["corrected_score"] for t in TASK_ORDER) / len(TASK_ORDER)) * 100.0
        if full_13 else None
    )

    slices: Dict[str, Optional[float]] = {}
    for sname, tids in SLICE_GROUPS.items():
        if all(t in task_stats for t in tids):
            slices[sname] = round(
                (sum(task_stats[t]["corrected_score"] for t in tids) / len(tids)) * 100.0, 2
            )
        else:
            slices[sname] = None

    return {
        "k": k,
        "complete": k_ok,
        "bdfe_9cell_pct": round(bdfe_9cell, 2) if (bdfe_9cell is not None and k_ok) else None,
        "task_eq_13_pct": round(task_eq_13, 2) if (task_eq_13 is not None and k_ok) else None,
        "slices_pct": slices,
    }


def compute_local_to_global_progression(task_stats: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute the 4-level disjoint Local -> Global progression ladder with Stage-1 -> Strict drop."""
    rows: List[Dict[str, Any]] = []
    for key, label, tids in PROGRESSION_LEVELS:
        present = [task_stats[t] for t in tids if t in task_stats]
        if not present:
            continue
        n_tot = sum(x["n_denom"] for x in present)
        s1_tot = sum(x["stage1_passed"] for x in present)
        st_tot = sum(x["strict_passed"] for x in present)
        s1_pct = (s1_tot / n_tot) * 100.0 if n_tot else 0.0
        st_pct = (st_tot / n_tot) * 100.0 if n_tot else 0.0
        corr_pct = (sum(x["corrected_score"] for x in present) / len(present)) * 100.0
        rows.append({
            "level_key": key,
            "level_label": label,
            "tasks": tids,
            "n_targets": n_tot,
            "stage1_passed": s1_tot,
            "strict_passed": st_tot,
            "stage1_pct": round(s1_pct, 2),
            "strict_pct": round(st_pct, 2),
            "corrected_pct": round(corr_pct, 2),
            "stage_drop_pp": round(s1_pct - st_pct, 2),
        })
    return rows


def paired_cluster_bootstrap(
    diff_by_cluster: Dict[str, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired cluster bootstrap returning (mean, ci_low, ci_high)."""
    vals = np.array(list(diff_by_cluster.values()), dtype=float)
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
