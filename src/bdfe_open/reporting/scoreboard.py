"""Multi-track scoreboard and Local -> Global progression reporter (CLI table, Markdown, JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

RES_DIR = Path(__file__).resolve().parent.parent / "resources"


def load_reference_summary() -> Dict[str, Any]:
    path = RES_DIR / "paper_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(v: Optional[float]) -> str:
    return "   —  " if v is None else f"{v:6.2f}"


def render_scoreboard_table(
    summary: Dict[str, Any],
    *,
    tracks: Optional[List[str]] = None,
    extra_runs: Optional[List[Dict[str, Any]]] = None,
    as_markdown: bool = False,
) -> str:
    """Render the multi-track scoreboard across A0, A1, AT, B, Native, and Random."""
    allowed = set(tracks) if tracks else {"A0", "A1", "AT", "B", "Native", "Random"}
    rows = [r for r in summary["scoreboard"] if r["track"] in allowed]
    if extra_runs:
        rows = list(extra_runs) + rows

    lines: List[str] = []
    if as_markdown:
        lines.append("| Track | Model | BDFE@1 | BDFE@4 | Local(4) | SeqIF(2) | Struct(3) | CoDes(4) | Macro3D(7) | Global(9) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            p4 = "—" if r.get("bdfe_p4") is None else f"{r['bdfe_p4']:.2f}"
            lines.append(
                f"| {r['track']} | {r['model']} | {r['bdfe_p1']:.2f} | {p4} | "
                f"{r['local_4']:.2f} | {r['seq_if_2']:.2f} | {r['struct_3']:.2f} | "
                f"{r['codesign_4']:.2f} | {r['macro3d_7']:.2f} | {r['global_9']:.2f} |"
            )
        return "\n".join(lines)

    hdr = (
        f"BDFE {summary['dataset_version']} ({summary['evaluator_version']}) | "
        f"{summary['n_tasks']} tasks | {summary['n_targets']} targets | {summary['n_clusters']} clusters\n"
    )
    lines.append(hdr)
    lines.append(
        f"{'Track':<7} {'Model':<29} {'BDFE@1':>6} {'BDFE@4':>6}  "
        f"{'Loc4':>6} {'Seq2':>6} {'Str3':>6} {'CoD4':>6}  {'M3D7':>6} {'Glb9':>6}"
    )
    lines.append("─" * 100)
    for r in rows:
        lines.append(
            f"{r['track']:<7} {r['model']:<29} {_fmt(r.get('bdfe_p1'))} {_fmt(r.get('bdfe_p4'))}  "
            f"{_fmt(r.get('local_4'))} {_fmt(r.get('seq_if_2'))} {_fmt(r.get('struct_3'))} {_fmt(r.get('codesign_4'))}  "
            f"{_fmt(r.get('macro3d_7'))} {_fmt(r.get('global_9'))}"
        )

    if "AT" in allowed and summary.get("track_at_48"):
        lines.append("\nTrack AT — 48-Target Matched Multi-Turn Text-Only Control (Raw Pass@1)")
        lines.append(f"{'Model':<24} {'A0 (No-Tool)':>16} {'AT (Text-Only)':>16} {'A1 (Harbor)':>16} {'Refusals A1->AT':>16}")
        lines.append("─" * 92)
        for row in summary["track_at_48"]:
            lines.append(
                f"{row['model']:<24} "
                f"{row['a0_pass']:2d}/48 ({row['a0_pct']:5.2f}%) "
                f"{row['at_pass']:2d}/48 ({row['at_pct']:5.2f}%) "
                f"{row['a1_pass']:2d}/48 ({row['a1_pct']:5.2f}%) "
                f"{row['a1_refusals']:>5d} -> {row['at_refusals']:<5d}"
            )

    if "B" in allowed and summary.get("track_b_per_task_best"):
        lines.append("\nTrack B — Top Audited Specialist per Task (28 Pre-2026 Models)")
        lines.append(f"{'Task':<6} {'Top @1 Specialist':<22} {'Pass@1':>7}   {'Top @4 Specialist':<22} {'Pass@4':>7}")
        lines.append("─" * 70)
        for tid, info in summary["track_b_per_task_best"].items():
            lines.append(
                f"{tid:<6} {info['p1_model']:<22} {info['p1_score']:6.2f}%   "
                f"{info['p4_model']:<22} {info['p4_score']:6.2f}%"
            )
    return "\n".join(lines)


def render_local_to_global_report(
    summary: Dict[str, Any],
    *,
    models: Optional[List[str]] = None,
) -> str:
    """Render the Local -> Global progression ladder (Stage-1 Geometry vs Strict Global Refold)."""
    prog_map = summary.get("local_to_global_stage_progression", {})
    selected = models or ["A0:GPT-6.3 Astra", "A0:GPT-6.2 Sol", "A1:GPT-6.2 Sol", "A1:GPT-6.3 Astra", "A1:Kimi K3.1 Pro"]
    lines: List[str] = ["\nLOCAL -> GLOBAL PROGRESSION (Stage-1 Geometry/Chemistry vs. Strict Global Pass@1)"]

    for key in selected:
        rows = prog_map.get(key)
        if not rows:
            continue
        lines.append(f"\n[{key}]")
        lines.append(f"{'Progression Level':<46} {'N':>4}  {'Stage-1':>14}  {'Strict':>14}  {'Drop (pp)':>9}")
        lines.append("─" * 95)
        for r in rows:
            lines.append(
                f"{r['level_label']:<46} {r['n_targets']:>4}  "
                f"{r['stage1_passed']:>3d}/{r['n_targets']:<3d} ({r['stage1_pct']:5.1f}%)  "
                f"{r['strict_passed']:>3d}/{r['n_targets']:<3d} ({r['strict_pct']:5.1f}%)  "
                f"{r['stage_drop_pp']:>+8.2f}"
            )

    if summary.get("m7_stage_cliff"):
        lines.append("\nM7 Discontinuous Protein Motif Cliff (44 Targets, Pass@4)")
        lines.append(f"{'System':<32} {'Stage 1 Geom':>13} {'Stage 2a Motif':>15} {'ESMFold Glob':>13} {'Protenix Glob':>14} {'Drop (pp)':>10}")
        lines.append("─" * 101)
        for m in summary["m7_stage_cliff"]:
            lines.append(
                f"{m['model']:<32} {m['stage1_geom']:>8d}/44   {m['stage2a_motif']:>10d}/44   "
                f"{m['stage2b_esm']:>8d}/44   {m['stage2b_protenix']:>9d}/44   {m['drop_pp']:>+9.2f}"
            )

    ps = summary.get("paired_10model_shift")
    if ps:
        lines.append(
            f"\n10-Model Paired Agent - No-Tool Shift (95% 508-cluster CI): "
            f"All 9-Cell {ps['all_9cell_pp']:+.2f} pp {ps['all_ci']} | "
            f"Local Chemistry {ps['local_4_pp']:+.2f} pp {ps['local_ci']} vs. "
            f"Global Folding {ps['folding_9_pp']:+.2f} pp {ps['folding_ci']}"
        )
    return "\n".join(lines)
