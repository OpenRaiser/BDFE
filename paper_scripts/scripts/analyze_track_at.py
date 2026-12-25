#!/usr/bin/env python3.12
"""
Analyze matched 3-protocol Track A0 vs Track AT (Multi-Turn Text-Only, No Bash) vs Track A1 (Harbor)
on the pre-registered 48-target stratified subset (6 tasks x 8 targets, seed=2027) for GPT-6.3 Astra and GPT-6.2 Sol.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import random
from typing import Any, Dict, List, Tuple

ROOT = pathlib.Path("<BDFE_ROOT>")
MANIFEST = ROOT / "data" / "mvp9_v2" / "track_at_manifest_48.json"
AT_PRED_DIR = ROOT / "outputs" / "track_at_v4" / "predictions"
AT_EVAL_DIR = ROOT / "outputs" / "track_at_v4" / "eval"
MAIN_EVAL_DIR = ROOT / "outputs" / "eval_v2"
MAIN_PRED_DIR = ROOT / "outputs" / "predictions_v2"
OUT_PATH = ROOT / "paper" / "scratch" / "track_at_results.json"

TASKS = ["M1", "M2", "M4", "M6", "M9", "M11"]
LOCAL_TASKS = ["M4", "M11"]
GLOBAL_TASKS = ["M1", "M2", "M6", "M9"]

MODELS = [
    ("GPT-6.3 Astra", "gpt-6.3-astra", "aihub:gpt-6.3-astra", "trackAT:gpt-6.3-astra", "harbor:gpt-6.3-astra_3600s", "trackA1_harbor_aihub_gpt-6.3-astra_3600s"),
    ("GPT-6.2 Sol",   "gpt-6.2-sol",   "aihub:gpt-6.2-sol",   "trackAT:gpt-6.2-sol",   "harbor:gpt-6.2-sol",         "trackA1_harbor_aihub_gpt-6.2-sol"),
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial p-value for p=0.5
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, p)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    selected = manifest["selected_targets"]

    # Load main A0/A1 scored rows (sample_idx==0)
    main_scores: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for f in sorted(MAIN_EVAL_DIR.glob("scored_*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("variant", "main") != "main" or int(r.get("sample_idx", 0)) != 0:
                continue
            main_scores[(r["model"], r["task_id"], r["target_id"])] = r

    # Load AT scored rows
    at_scores: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for f in sorted(AT_EVAL_DIR.glob("scored_*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("variant", "main") != "main" or int(r.get("sample_idx", 0)) != 0:
                continue
            at_scores[(r["model"], r["task_id"], r["target_id"])] = r

    # Load AT telemetry
    at_tele: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for f in sorted(AT_PRED_DIR.glob("trackAT_*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            at_tele[(r["model"], r["task_id"], r["target_id"])] = r

    # Load Harbor A1 refusal flags
    a1_refused: Dict[Tuple[str, str, str], bool] = {}
    for label, slug, m0, mat, m1, hprefix in MODELS:
        for t in TASKS:
            hp = MAIN_PRED_DIR / f"{hprefix}_{t}.jsonl"
            if not hp.exists():
                continue
            for l in hp.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                if r.get("variant", "main") != "main" or int(r.get("sample_idx", 0)) != 0:
                    continue
                err = str(r.get("error") or "").lower()
                fr = str(r.get("finish_reason") or "").lower()
                is_ref = ("safety" in err or "badrequesterror" in err or "content_filter" in err or fr == "safety_refusal" or bool(r.get("harbor_safety_refusal")))
                a1_refused[(m1, t, r["target_id"])] = is_ref

    report: Dict[str, Any] = {"manifest": manifest, "models": {}}

    for label, slug, m0, mat, m1, _ in MODELS:
        m_res: Dict[str, Any] = {"by_task": {}, "slices": {}, "discordant": {}}
        all_pairs = [(t, tid) for t in TASKS for tid in selected[t]]

        def summarize(pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
            n = len(pairs)
            a0_p = [bool(main_scores.get((m0, t, tid), {}).get("strict_pass")) for t, tid in pairs]
            at_p = [bool(at_scores.get((mat, t, tid), {}).get("strict_pass")) for t, tid in pairs]
            a1_p = [bool(main_scores.get((m1, t, tid), {}).get("strict_pass")) for t, tid in pairs]
            a0_prs = [bool(main_scores.get((m0, t, tid), {}).get("parseable")) for t, tid in pairs]
            at_prs = [bool(at_scores.get((mat, t, tid), {}).get("parseable")) for t, tid in pairs]
            a1_prs = [bool(main_scores.get((m1, t, tid), {}).get("parseable")) for t, tid in pairs]
            at_ref = [at_tele.get((mat, t, tid), {}).get("at_telemetry", {}).get("final_status") == "safety_refusal" for t, tid in pairs]
            a1_ref = [bool(a1_refused.get((m1, t, tid), False)) for t, tid in pairs]
            at_turns = [at_tele.get((mat, t, tid), {}).get("at_telemetry", {}).get("turns_used", 0) for t, tid in pairs]
            at_toks = [at_tele.get((mat, t, tid), {}).get("usage", {}).get("completion_tokens", 0) for t, tid in pairs]

            def pair_2x2(xs: List[bool], ys: List[bool]) -> Dict[str, Any]:
                a = sum(1 for x, y in zip(xs, ys) if x and y)
                b = sum(1 for x, y in zip(xs, ys) if x and not y)
                c = sum(1 for x, y in zip(xs, ys) if not x and y)
                d = sum(1 for x, y in zip(xs, ys) if not x and not y)
                return {"a": a, "b": b, "c": c, "d": d, "net": c - b, "mcnemar_p": round(mcnemar_exact(b, c), 4)}

            # Paired bootstrap 95% CIs on differences
            rng = random.Random(2027)
            d_at_a0, d_a1_at, d_a1_a0 = [], [], []
            for _ in range(2000):
                idxs = [rng.randrange(n) for _ in range(n)]
                s0 = sum(a0_p[i] for i in idxs) / n
                st = sum(at_p[i] for i in idxs) / n
                s1 = sum(a1_p[i] for i in idxs) / n
                d_at_a0.append(st - s0)
                d_a1_at.append(s1 - st)
                d_a1_a0.append(s1 - s0)
            for arr in (d_at_a0, d_a1_at, d_a1_a0):
                arr.sort()

            r0, rt, r1 = sum(a0_p) / n, sum(at_p) / n, sum(a1_p) / n
            return {
                "n": n,
                "a0_pass": sum(a0_p), "a0_pct": round(100 * r0, 2), "a0_parse_pct": round(100 * sum(a0_prs) / n, 2),
                "at_pass": sum(at_p), "at_pct": round(100 * rt, 2), "at_parse_pct": round(100 * sum(at_prs) / n, 2),
                "a1_pass": sum(a1_p), "a1_pct": round(100 * r1, 2), "a1_parse_pct": round(100 * sum(a1_prs) / n, 2),
                "at_safety_refusals": sum(at_ref),
                "a1_safety_refusals": sum(a1_ref),
                "at_mean_turns": round(sum(at_turns) / n, 2),
                "at_mean_comp_tokens": round(sum(at_toks) / n, 1),
                "delta_at_minus_a0_pp": round(100 * (rt - r0), 2),
                "delta_at_minus_a0_ci95": [round(100 * d_at_a0[50], 2), round(100 * d_at_a0[1950], 2)],
                "delta_a1_minus_at_pp": round(100 * (r1 - rt), 2),
                "delta_a1_minus_at_ci95": [round(100 * d_a1_at[50], 2), round(100 * d_a1_at[1950], 2)],
                "delta_a1_minus_a0_pp": round(100 * (r1 - r0), 2),
                "delta_a1_minus_a0_ci95": [round(100 * d_a1_a0[50], 2), round(100 * d_a1_a0[1950], 2)],
                "pairs_a0_vs_at": pair_2x2(a0_p, at_p),
                "pairs_at_vs_a1": pair_2x2(at_p, a1_p),
                "pairs_a0_vs_a1": pair_2x2(a0_p, a1_p),
            }

        for t in TASKS:
            m_res["by_task"][t] = summarize([(t, tid) for tid in selected[t]])
        m_res["slices"]["all_48"] = summarize(all_pairs)
        m_res["slices"]["local_16"] = summarize([(t, tid) for t in LOCAL_TASKS for tid in selected[t]])
        m_res["slices"]["global_32"] = summarize([(t, tid) for t in GLOBAL_TASKS for tid in selected[t]])
        report["models"][label] = m_res

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for label, m_res in report["models"].items():
        print(f"\n=== {label} (48 matched targets) ===")
        for sk in ("all_48", "local_16", "global_32"):
            s = m_res["slices"][sk]
            print(f"  {sk:9s} (n={s['n']:2d}): A0={s['a0_pass']:2d} ({s['a0_pct']:5.1f}%) | AT={s['at_pass']:2d} ({s['at_pct']:5.1f}%, prs={s['at_parse_pct']:5.1f}%, ref={s['at_safety_refusals']}, turns={s['at_mean_turns']}) | A1={s['a1_pass']:2d} ({s['a1_pct']:5.1f}%, prs={s['a1_parse_pct']:5.1f}%, ref={s['a1_safety_refusals']}) | d(AT-A0)={s['delta_at_minus_a0_pp']:+.1f} | d(A1-AT)={s['delta_a1_minus_at_pp']:+.1f}")
        for t in TASKS:
            s = m_res["by_task"][t]
            print(f"    {t:3s}: A0={s['a0_pass']}/8  AT={s['at_pass']}/8 (ref={s['at_safety_refusals']})  A1={s['a1_pass']}/8 (ref={s['a1_safety_refusals']})")


if __name__ == "__main__":
    main()
