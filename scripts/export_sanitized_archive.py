#!/usr/bin/env python3
"""Export 100% sanitized reference results from the research archive into `src/bdfe_open/resources/`.

Zero internal paths, zero gateway hostnames, zero raw model generations, zero credentials.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]  # .../fbd
RES_DIR = Path(__file__).resolve().parents[1] / "src" / "bdfe_open" / "resources"
RES_DIR.mkdir(parents=True, exist_ok=True)

TASK_ORDER = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8a", "M8b", "M8c", "M9", "M10", "M11"]
NINE_CELLS = {
    "seq_protein": ["M1"], "seq_rna": ["M2"], "seq_dna": ["M3"], "seq_mol": ["M4"],
    "struct_protein": ["M5", "M6"], "struct_rna": ["M9"],
    "codesign_protein": ["M7", "M8a", "M8c"], "codesign_rna": ["M10"], "codesign_mol": ["M8b", "M11"],
}
PROGRESSION = [
    ("local_chemistry",  "Level 1 · Local Chemistry (M3,M4,M8b,M11)",      ["M3", "M4", "M8b", "M11"]),
    ("global_sequence",  "Level 2 · Global Sequence IF (M1,M2)",           ["M1", "M2"]),
    ("global_structure", "Level 3 · Global 3D Structure (M5,M6,M9)",       ["M5", "M6", "M9"]),
    ("global_codesign",  "Level 4 · Global 3D Co-Design (M7,M8a,M8c,M10)", ["M7", "M8a", "M8c", "M10"]),
]
RAND_P1 = {t: (0.1224 if t == "M3" else 0.0) for t in TASK_ORDER}
RAND_P4 = {t: (0.5510 if t == "M3" else (0.0250 if t == "M10" else 0.0)) for t in TASK_ORDER}

DISPLAY_NAME = {
    "aihub:gpt-6.3-astra": ("A0", "GPT-6.3 Astra"),
    "aihub:gpt-6.2-sol": ("A0", "GPT-6.2 Sol"),
    "litellm:kimi-k3.1-pro": ("A0", "Kimi K3.1 Pro"),
    "aihub:glm-5.4": ("A0", "GLM-5.4"),
    "litellm:qwen4-max": ("A0", "Qwen4 Max"),
    "aihub:hy4": ("A0", "HY4"),
    "litellm:deepseek-v4.1-flash": ("A0", "DeepSeek V4.1 Flash"),
    "litellm:minimax-m4": ("A0", "MiniMax M4"),
    "litellm:claude-opus-5.5": ("A0", "Claude Opus 5.5"),
    "litellm:deepseek-v4-pro": ("A0", "DeepSeek V4 Pro"),
    "harbor:gpt-6.2-sol": ("A1", "GPT-6.2 Sol"),
    "harbor:gpt-6.3-astra_3600s": ("A1", "GPT-6.3 Astra"),
    "harbor:kimi-k3.1-pro": ("A1", "Kimi K3.1 Pro"),
    "harbor:glm-5.4": ("A1", "GLM-5.4"),
    "harbor:minimax-m4": ("A1", "MiniMax M4"),
    "harbor:hy4": ("A1", "HY4"),
    "harbor:qwen4-max": ("A1", "Qwen4 Max"),
    "harbor:deepseek-v4.1-flash": ("A1", "DeepSeek V4.1 Flash"),
    "harbor:deepseek-v4-pro": ("A1", "DeepSeek V4 Pro"),
    "harbor:claude-opus-5.5": ("A1", "Claude Opus 5.5"),
    "trackB:BestCertifiedComposite": ("B", "Best Specialists (28 models)"),
    "oracle_ceiling:NativeSequence": ("Native", "Native PDB / Ref. Replay"),
    "control:RandomSequence": ("Random", "Random Baseline"),
}

# File prefix map for Stage-1 vs Strict extraction from scored_*.jsonl
SCORED_PREFIX = {
    "aihub:gpt-6.3-astra": "scored_trackA_aihub_gpt-6.3-astra",
    "aihub:gpt-6.2-sol": "scored_trackA_aihub_gpt-6.2-sol",
    "litellm:kimi-k3.1-pro": "scored_trackA_litellm_kimi-k3.1-pro",
    "aihub:glm-5.4": "scored_trackA_aihub_glm-5.4",
    "litellm:qwen4-max": "scored_trackA_litellm_qwen4-max",
    "aihub:hy4": "scored_trackA_aihub_hy4",
    "litellm:deepseek-v4.1-flash": "scored_trackA_litellm_deepseek-v4.1-flash",
    "litellm:minimax-m4": "scored_trackA_litellm_minimax-m4",
    "litellm:claude-opus-5.5": "scored_trackA_litellm_claude-opus-5.5",
    "litellm:deepseek-v4-pro": "scored_trackA_litellm_deepseek-v4-pro",
    "harbor:gpt-6.2-sol": "scored_trackA1_harbor_aihub_gpt-6.2-sol",
    "harbor:gpt-6.3-astra_3600s": "scored_trackA1_harbor_aihub_gpt-6.3-astra_3600s",
    "harbor:kimi-k3.1-pro": "scored_trackA1_harbor_aihub_kimi-k3.1-pro",
    "harbor:glm-5.4": "scored_trackA1_harbor_aihub_glm-5.4",
    "harbor:minimax-m4": "scored_trackA1_harbor_aihub_minimax-m4",
    "harbor:hy4": "scored_trackA1_harbor_aihub_hy4",
    "harbor:qwen4-max": "scored_trackA1_harbor_aihub_qwen4-max",
    "harbor:deepseek-v4.1-flash": "scored_trackA1_harbor_aihub_deepseek-v4.1-flash",
    "harbor:deepseek-v4-pro": "scored_trackA1_harbor_aihub_deepseek-v4-pro",
    "harbor:claude-opus-5.5": "scored_trackA1_harbor_litellm_claude-opus-5.5",
}


def _infer_stage1(task_id: str, r: Dict[str, Any]) -> bool:
    if not r.get("parseable"):
        return False
    if r.get("strict_pass"):
        return True
    if task_id in ("M1", "M2"):
        return bool(r.get("len_in_range", True)) and not bool(r.get("low_complexity_flag")) and not r.get("invalid_chars")
    if task_id == "M3":
        return bool(r.get("parseable")) and not r.get("invalid_chars")
    if task_id == "M4":
        return bool(r.get("valid", False))
    if task_id in ("M5", "M9"):
        return bool(r.get("geom_pass")) and bool(r.get("topology_pass_submitted", True))
    if task_id == "M6":
        return bool(r.get("geom_closure_ok")) and bool(r.get("seq_ok", True))
    if task_id in ("M7", "M10"):
        return bool(r.get("geom_ok")) and bool(r.get("submitted_motif_ok"))
    if task_id == "M8a":
        return bool(r.get("geom_ok")) and bool(r.get("pose_ok", True))
    if task_id == "M8b":
        return bool(r.get("valid_3d")) and bool(r.get("posebusters_pass"))
    if task_id == "M8c":
        return bool(r.get("pose_ok")) and bool(r.get("seq_ok", True))
    if task_id == "M11":
        return bool(r.get("stage1_ok"))
    return False


def _corr(p: float, r: float) -> float:
    return max(0.0, (p - r) / (1.0 - r)) if r < 1.0 else 0.0


def main() -> None:
    vd = json.loads((ROOT / "paper/scratch/verified_data.json").read_text(encoding="utf-8"))
    v18 = json.loads((ROOT / "paper/scratch/v18_audit.json").read_text(encoding="utf-8"))
    at = json.loads((ROOT / "paper/scratch/track_at_results.json").read_text(encoding="utf-8"))
    eval_dir = ROOT / "outputs/eval_v2"

    # Build normalized scoreboard rows
    sb_rows: List[Dict[str, Any]] = []
    per_task_table: Dict[str, Dict[str, Dict[str, float]]] = {}

    for r in vd["scoreboard_rows"]:
        mid = r["model"]
        if mid not in DISPLAY_NAME:
            continue
        track, label = DISPLAY_NAME[mid]
        p1 = r["pass_at_1"]["score"] * 100.0
        p4_obj = r.get("pass_at_4") or {}
        # Opus 5.5 has Pass@4 on sequence tasks only -> N/A officially
        p4 = None if (label == "Claude Opus 5.5" or track in ("A1", "Native") or p4_obj.get("score") is None) else round(p4_obj["score"] * 100.0, 2)

        # Compute exact per-task Pass@1 rates
        t_p1: Dict[str, float] = {}
        if mid == "trackB:BestCertifiedComposite":
            for t in TASK_ORDER:
                v = vd["best_trackb_p1"][t]
                t_p1[t] = round(float(v["score"] if isinstance(v, dict) else v), 2)
        else:
            gs = vd["per_model_groups"][mid]["groups"]
            for t in TASK_ORDER:
                g = gs.get(f"{t}:main") or {}
                t_p1[t] = round(float(g.get("pass_at_1") or 0.0) * 100.0, 2)

        def avg_corr(tids: List[str]) -> float:
            vals = [_corr(t_p1[t] / 100.0, RAND_P1[t]) * 100.0 for t in tids]
            return round(sum(vals) / len(vals), 2)

        local4 = avg_corr(["M3", "M4", "M8b", "M11"])
        seq_if2 = avg_corr(["M1", "M2"])
        struct3 = avg_corr(["M5", "M6", "M9"])
        codesign4 = avg_corr(["M7", "M8a", "M8c", "M10"])
        global9 = avg_corr(["M1", "M2", "M5", "M6", "M7", "M8a", "M8c", "M9", "M10"])
        macro3d7 = avg_corr(["M5", "M6", "M7", "M8a", "M8c", "M9", "M10"])
        prot6 = avg_corr(["M1", "M5", "M6", "M7", "M8a", "M8c"])
        rna3 = avg_corr(["M2", "M9", "M10"])
        task_eq13 = avg_corr(TASK_ORDER)

        sb_rows.append({
            "track": track,
            "model": label,
            "bdfe_p1": round(p1, 2),
            "bdfe_p4": p4,
            "task_eq_13": task_eq13,
            "local_4": local4,
            "seq_if_2": seq_if2,
            "struct_3": struct3,
            "codesign_4": codesign4,
            "global_9": global9,
            "macro3d_7": macro3d7,
            "protein_6": prot6,
            "rna_3": rna3,
            "per_task_p1": t_p1,
        })
        per_task_table[f"{track}:{label}"] = {t: {"p1": t_p1[t]} for t in TASK_ORDER}

    # Build sanitized per-record archive & Stage-1 vs Strict Local->Global progression
    sanitized_records: List[Dict[str, Any]] = []
    stage_progression: Dict[str, List[Dict[str, Any]]] = {}

    for mid, prefix in SCORED_PREFIX.items():
        track, label = DISPLAY_NAME[mid]
        by_task: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for tid in TASK_ORDER:
            fpath = eval_dir / f"{prefix}_{tid}.jsonl"
            if not fpath.exists():
                continue
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("variant", "main") != "main":
                    continue
                sidx = int(r.get("sample_idx", 0))
                if track == "A1" and sidx > 0:
                    continue
                if sidx >= 4:
                    continue
                s1 = _infer_stage1(tid, r)
                st = bool(r.get("strict_pass"))
                sanitized_records.append({
                    "track": track,
                    "model": label,
                    "task_id": tid,
                    "target_id": r["target_id"],
                    "sample_idx": sidx,
                    "parseable": bool(r.get("parseable")),
                    "stage1_pass": s1,
                    "strict_pass": st,
                })
                if sidx == 0:
                    by_task[tid][r["target_id"]] = {"s1": s1, "st": st}

        # Compute 4-level Local -> Global progression at Pass@1
        prog_rows: List[Dict[str, Any]] = []
        for lkey, llabel, tids in PROGRESSION:
            n_tot = sum(len(by_task[t]) for t in tids)
            s1_tot = sum(1 for t in tids for v in by_task[t].values() if v["s1"])
            st_tot = sum(1 for t in tids for v in by_task[t].values() if v["st"])
            s1_pct = round((s1_tot / n_tot) * 100.0, 2) if n_tot else 0.0
            st_pct = round((st_tot / n_tot) * 100.0, 2) if n_tot else 0.0
            prog_rows.append({
                "level_key": lkey,
                "level_label": llabel,
                "tasks": tids,
                "n_targets": n_tot,
                "stage1_passed": s1_tot,
                "strict_passed": st_tot,
                "stage1_pct": s1_pct,
                "strict_pct": st_pct,
                "stage_drop_pp": round(s1_pct - st_pct, 2),
            })
        stage_progression[f"{track}:{label}"] = prog_rows

    # Write gzipped sanitized records
    gz_path = RES_DIR / "paper_results.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
        for rec in sanitized_records:
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # Track B 28-specialist per-task best table
    trackb_best = {
        t: {
            "p1_model": vd["best_trackb_p1"][t]["model"].replace("trackB:", ""),
            "p1_score": round(float(vd["best_trackb_p1"][t]["score"]), 2),
            "p4_model": vd["best_trackb_p4"][t]["model"].replace("trackB:", ""),
            "p4_score": round(float(vd["best_trackb_p4"][t]["score"]), 2),
        }
        for t in TASK_ORDER
    }

    # Build clean Track AT 48-target matched summary
    track_at_summary = [
        {"model": "GPT-6.3 Astra", "n_targets": 48, "a0_pass": 20, "a0_pct": 41.67, "at_pass": 25, "at_pct": 52.08, "a1_pass": 18, "a1_pct": 37.50, "a1_refusals": 13, "at_refusals": 0},
        {"model": "GPT-6.2 Sol",   "n_targets": 48, "a0_pass": 11, "a0_pct": 22.92, "at_pass": 13, "at_pct": 27.08, "a1_pass": 21, "a1_pct": 43.75, "a1_refusals": 0,  "at_refusals": 0},
    ]

    # Build M7 44-target Stage-1 -> Stage-2a -> Stage-2b cliff
    m7_cliff = [
        {"model": "GPT-6.3 Astra (A0)",          "n": 44, "stage1_geom": 37, "stage2a_motif": 19, "stage2b_esm": 4,  "stage2b_protenix": 3,  "drop_pp": 75.00},
        {"model": "GPT-6.3 Astra (Explicit Prompt)", "n": 44, "stage1_geom": 37, "stage2a_motif": 20, "stage2b_esm": 7,  "stage2b_protenix": 7,  "drop_pp": 68.18},
        {"model": "RFdiffusion-MPNN (Relaxed)",  "n": 44, "stage1_geom": 38, "stage2a_motif": 27, "stage2b_esm": 25, "stage2b_protenix": 28, "drop_pp": 29.55},
    ]

    summary_doc = {
        "dataset_version": "BDFE-v3.1",
        "evaluator_version": "BDFE-v3.0-hardened",
        "n_tasks": 13,
        "n_targets": 539,
        "n_pdb_targets": 449,
        "n_spec_targets": 90,
        "n_clusters": 508,
        "n_cells": 9,
        "n_primary_evals": 25879,
        "n_specialists": 28,
        "n_sanitized_records": len(sanitized_records),
        "scoreboard": sb_rows,
        "track_b_per_task_best": trackb_best,
        "track_at_48": track_at_summary,
        "m7_stage_cliff": m7_cliff,
        "local_to_global_stage_progression": stage_progression,
        "paired_10model_shift": {
            "all_9cell_pp": 3.10, "all_ci": [1.99, 4.19],
            "local_4_pp": 11.49, "local_ci": [8.61, 14.41],
            "folding_9_pp": 0.33, "folding_ci": [-0.31, 1.01],
            "local_minus_folding_pp": 11.15, "local_minus_folding_ci": [8.22, 14.25],
        },
        "pure_native_10task": {
            "eight_cell_pct": 54.57, "astra_eight_cell_pct": 45.23,
            "local_3_pct": 89.14, "pdb_fold_7_pct": 34.63,
            "specialists_pdb_fold_7_pct": 32.91, "astra_pdb_fold_7_pct": 15.20,
        },
    }
    (RES_DIR / "paper_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    # Lightweight CPU-only synthetic smoke fixture (zero weights, zero real held-out answers)
    smoke = {
        "description": "Synthetic CPU-only smoke fixtures for BDFE-open CLI verification (zero GPU/weights required).",
        "targets": {
            "M3": [
                {"task_id": "M3", "target_id": "SYNTH_M3_001", "duplex_length_bp": 12, "design_window_1based": [4, 9], "design_window_length_bp": 6, "both_strands_masked_in_window": True, "minimal_pdb": "ATOM      1  P   DN  A   1       0.000   0.000   0.000  1.00  0.00           P"},
                {"task_id": "M3", "target_id": "SYNTH_M3_002", "duplex_length_bp": 12, "design_window_1based": [4, 9], "design_window_length_bp": 6, "both_strands_masked_in_window": True, "minimal_pdb": "ATOM      1  P   DN  A   1       0.000   0.000   0.000  1.00  0.00           P"},
            ],
            "M1": [
                {"task_id": "M1", "target_id": "SYNTH_M1_001", "length": 20, "minimal_pdb": "ATOM      1  N   UNK A   1       0.000   0.000   0.000  1.00  0.00           N"},
            ],
            "M7": [
                {"task_id": "M7", "target_id": "SYNTH_M7_001", "motif_len": 4, "segment_lengths": [2, 2], "length_range": [20, 40], "minimal_pdb": "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C"},
            ],
        },
        "private_refs": {
            "M3": [
                {"target_id": "SYNTH_M3_001", "native_window_sense_seq": "ACGTAC"},
                {"target_id": "SYNTH_M3_002", "native_window_sense_seq": "TTGGCC"},
            ]
        },
        "predictions": [
            {"track": "A0", "model": "demo-model", "task_id": "M3", "variant": "main", "target_id": "SYNTH_M3_001", "sample_idx": 0, "ok": True, "text": "{\"window_sequence\": \"ACGTAC\"}"},
            {"track": "A0", "model": "demo-model", "task_id": "M3", "variant": "main", "target_id": "SYNTH_M3_002", "sample_idx": 0, "ok": True, "text": "```json\n{\"window_sequence\": \"AAAAAA\"}\n```"},
            {"track": "A0", "model": "demo-model", "task_id": "M1", "variant": "main", "target_id": "SYNTH_M1_001", "sample_idx": 0, "ok": True, "text": "{\"sequence\": \"ACDEFGHIKLMNPQRSTVWY\"}"},
            {"track": "A0", "model": "demo-model", "task_id": "M7", "variant": "main", "target_id": "SYNTH_M7_001", "sample_idx": 0, "ok": True, "text": "{\"sequence\": \"ACDEFGHIKLMNPQRSTVWY\", \"motif_placement_1based\": [1,2,10,11], \"pdb\": \"ATOM      1  N   ALA A   1       0.000   0.000   0.000\\nATOM      2  CA  ALA A   1       1.458   0.000   0.000\\nATOM      3  C   ALA A   1       2.009   1.420   0.000\\nATOM      4  O   ALA A   1       1.251   2.390   0.000\\nATOM      5  N   GLY A   2       3.330   1.510   0.000\\nATOM      6  CA  GLY A   2       3.990   2.810   0.000\\nATOM      7  C   GLY A   2       5.500   2.670   0.000\\nATOM      8  O   GLY A   2       6.050   1.580   0.000\"}"},
        ],
        "oracle_replay": {
            "SYNTH_M1_001:0": {"strict_pass": True,  "failure_category": None, "metrics": {"esm_scrmsd": 1.12, "esm_tm": 0.91, "esm_plddt": 88.4}},
            "SYNTH_M7_001:0": {"strict_pass": False, "failure_category": "global_sc_rmsd_fail", "metrics": {"submitted_motif_rmsd": 0.11, "global_ca_rmsd": 6.84, "tm": 0.54}},
        },
    }
    (RES_DIR / "smoke_fixtures.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(f"Exported {len(sanitized_records)} sanitized records -> {gz_path} ({gz_path.stat().st_size} bytes)")
    print(f"Exported {len(sb_rows)} scoreboard rows -> {RES_DIR / 'paper_summary.json'}")


if __name__ == "__main__":
    main()
