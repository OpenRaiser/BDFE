"""Unified `bdfe` console CLI for reproducing Track A0, Track A1 (Harbor), scoring, and reports."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from . import DATASET_VERSION, EVALUATOR_VERSION, __version__
from .client import ProviderConfig
from .evaluation.scorer import score_predictions_file
from .reporting.scoreboard import load_reference_summary, render_local_to_global_report, render_scoreboard_table
from .runners.track_a0 import run_track_a0
from .runners.track_a1 import run_track_a1


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(f"bdfe-open {__version__} | dataset={DATASET_VERSION} | evaluator={EVALUATOR_VERSION}")
    checks = {
        "python": True,
        "harbor_cli": bool(shutil.which("harbor")),
        "docker_cli": bool(shutil.which("docker")),
        "OPENAI_API_KEY_set": bool(os.environ.get("OPENAI_API_KEY")),
        "ANTHROPIC_API_KEY_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }
    for mod in ("numpy", "yaml", "requests", "rdkit", "Bio", "torch"):
        try:
            __import__(mod)
            checks[f"pkg:{mod}"] = True
        except ImportError:
            checks[f"pkg:{mod}"] = False
    for k, ok in checks.items():
        print(f"  [{'OK' if ok else '--'}] {k}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    summary = load_reference_summary()
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()] if args.tracks else None
    views = {v.strip().lower() for v in args.views.split(",") if v.strip()}

    extra_runs = []
    for rp in (args.run or []):
        sfile = Path(rp) / "summary.json"
        if sfile.exists():
            sdata = json.loads(sfile.read_text(encoding="utf-8"))
            p1 = sdata.get("pass_at_1") or {}
            sl = p1.get("slices_pct") or {}
            extra_runs.append({
                "track": "Custom",
                "model": Path(rp).name,
                "bdfe_p1": p1.get("bdfe_9cell_pct") or 0.0,
                "bdfe_p4": (sdata.get("pass_at_4") or {}).get("bdfe_9cell_pct"),
                "local_4": sl.get("local_4") or 0.0,
                "seq_if_2": 0.0,
                "struct_3": 0.0,
                "codesign_4": 0.0,
                "macro3d_7": sl.get("macro3d_7") or 0.0,
                "global_9": sl.get("global_9") or 0.0,
            })

    if "scoreboard" in views:
        print(render_scoreboard_table(summary, tracks=tracks, extra_runs=extra_runs, as_markdown=args.markdown))
    if "progression" in views:
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        print(render_local_to_global_report(summary, models=models))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    res_dir = Path(__file__).resolve().parent / "resources"
    fix = json.loads((res_dir / "smoke_fixtures.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="bdfe_smoke_") as tmp:
        td = Path(tmp)
        data_dir = td / "data"
        (data_dir / "main").mkdir(parents=True)
        (data_dir / "private").mkdir(parents=True)
        for tid, rows in fix["targets"].items():
            (data_dir / "main" / f"{tid}_public.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
        for tid, rows in fix["private_refs"].items():
            (data_dir / "private" / f"{tid}_private.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
        pred_path = td / "predictions.jsonl"
        pred_path.write_text("\n".join(json.dumps(r) for r in fix["predictions"]) + "\n", encoding="utf-8")

        replay = {}
        for k, v in fix["oracle_replay"].items():
            t_id, sidx = k.rsplit(":", 1)
            replay[(t_id, int(sidx))] = v

        summary = score_predictions_file(
            pred_path, data_dir, td / "out", stage="all", subset_aware=True, oracle_replay=replay
        )
        print("[BDFE Offline Smoke Test — Synthetic Fixtures + Replayed Oracles]")
        for lvl in summary["local_to_global_p1"]:
            print(
                f"  {lvl['level_label']:<38} Stage-1: {lvl['stage1_passed']}/{lvl['n_targets']} "
                f"({lvl['stage1_pct']:5.1f}%) -> Strict: {lvl['strict_passed']}/{lvl['n_targets']} "
                f"({lvl['strict_pct']:5.1f}%) | Drop: {lvl['stage_drop_pp']:+.1f} pp"
            )
        assert summary["n_records"] == 4
        assert summary["per_task_p1"]["M3"]["strict_passed"] == 1
        assert summary["per_task_p1"]["M1"]["strict_passed"] == 1
        assert summary["per_task_p1"]["M7"]["stage1_passed"] == 1
        assert summary["per_task_p1"]["M7"]["strict_passed"] == 0
        print("OK: offline smoke test passed (Stage-1 geometry + replayed Stage-2 + Local->Global ladder verified).")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    summary = load_reference_summary()
    sb = {(r["track"], r["model"]): r for r in summary["scoreboard"]}
    assert sb[("A0", "GPT-6.3 Astra")]["bdfe_p1"] == 45.74
    assert sb[("A0", "GPT-6.3 Astra")]["bdfe_p4"] == 55.78
    assert sb[("A1", "GPT-6.2 Sol")]["bdfe_p1"] == 40.47
    assert sb[("B", "Best Specialists (28 models)")]["bdfe_p1"] == 42.05
    assert sb[("B", "Best Specialists (28 models)")]["bdfe_p4"] == 50.49
    assert sb[("Random", "Random Baseline")]["bdfe_p1"] == 0.0
    print(f"OK: verified golden paper reference ({summary['n_sanitized_records']} sanitized records, {len(sb)} tracks/models).")
    return 0


def _cmd_run_a0(args: argparse.Namespace) -> int:
    cfg = ProviderConfig(
        provider_type=args.provider,
        model=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        max_attempts=args.max_attempts,
        wall_timeout_sec=args.wall_timeout_sec,
    )
    out = run_track_a0(
        data_dir=Path(args.data_dir),
        run_dir=Path(args.run_dir),
        provider_cfg=cfg,
        tasks_spec=args.tasks,
        k=args.k,
        limit=args.limit,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        concurrency=args.concurrency,
        explicit_global_m7=args.explicit_global_m7,
    )
    print(f"Track A0 predictions written to: {out}")
    return 0


def _cmd_run_a1(args: argparse.Namespace) -> int:
    out = run_track_a1(
        data_dir=Path(args.data_dir),
        run_dir=Path(args.run_dir),
        model=args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        harbor_bin=args.harbor_bin,
        agent=args.agent,
        tasks_spec=args.tasks,
        limit=args.limit,
        max_turns=args.max_turns,
        agent_timeout_sec=args.timeout_sec,
        concurrency=args.concurrency,
        docker_image=args.docker_image,
        dry_run=args.dry_run,
    )
    print(f"Track A1 {'manifest (dry-run)' if args.dry_run else 'predictions'} written to: {out}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    pred_path = Path(args.pred) if args.pred else (run_dir / "predictions.jsonl")
    summary = score_predictions_file(
        pred_path, Path(args.data_dir), run_dir,
        stage=args.stage, subset_aware=args.subset_aware,
    )
    print(json.dumps(summary["pass_at_1"], indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="bdfe", description="BDFE-v3.1 Open-Source Benchmark & Evaluation CLI")
    ap.add_argument("--version", action="version", version=f"bdfe-open {__version__} ({DATASET_VERSION})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check local dependencies, Harbor CLI, and API key env vars")
    p_doc.set_defaults(func=_cmd_doctor)

    p_smk = sub.add_parser("smoke", help="Run zero-GPU offline smoke test on packaged synthetic fixtures")
    p_smk.set_defaults(func=_cmd_smoke)

    p_ver = sub.add_parser("verify", help="Verify bundled sanitized paper results against published golden scores")
    p_ver.set_defaults(func=_cmd_verify)

    p_rep = sub.add_parser("report", help="Print multi-track scoreboard & Local->Global progression report")
    p_rep.add_argument("--tracks", default="A0,A1,AT,B,Native,Random", help="Comma-separated tracks to display")
    p_rep.add_argument("--views", default="scoreboard,progression", help="Views: scoreboard,progression")
    p_rep.add_argument("--models", default=None, help="Optional comma-separated Track:Model keys for progression")
    p_rep.add_argument("--run", action="append", help="Optional scored run_dir(s) to compare against paper reference")
    p_rep.add_argument("--markdown", action="store_true", help="Emit Markdown table format")
    p_rep.add_argument("--json-out", default=None, help="Optional path to export JSON summary")
    p_rep.set_defaults(func=_cmd_report)

    p_a0 = sub.add_parser("run-a0", help="Run single-model zero-tool evaluation (Track A0)")
    p_a0.add_argument("--data-dir", required=True)
    p_a0.add_argument("--run-dir", required=True)
    p_a0.add_argument("--provider", default="openai", choices=["openai", "anthropic", "openai-compatible"])
    p_a0.add_argument("--model", required=True)
    p_a0.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_a0.add_argument("--base-url", default=None)
    p_a0.add_argument("--tasks", default="all")
    p_a0.add_argument("--k", type=int, default=4)
    p_a0.add_argument("--limit", type=int, default=None)
    p_a0.add_argument("--max-output-tokens", type=int, default=32768)
    p_a0.add_argument("--temperature", type=float, default=None)
    p_a0.add_argument("--reasoning-effort", default=None)
    p_a0.add_argument("--concurrency", type=int, default=4)
    p_a0.add_argument("--max-attempts", type=int, default=2)
    p_a0.add_argument("--wall-timeout-sec", type=float, default=1800.0)
    p_a0.add_argument("--explicit-global-m7", action="store_true")
    p_a0.set_defaults(func=_cmd_run_a0)

    p_a1 = sub.add_parser("run-a1", help="Run air-gapped Harbor coding-agent evaluation (Track A1)")
    p_a1.add_argument("--data-dir", required=True)
    p_a1.add_argument("--run-dir", required=True)
    p_a1.add_argument("--model", required=True)
    p_a1.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_a1.add_argument("--base-url", default=None)
    p_a1.add_argument("--harbor-bin", default="harbor")
    p_a1.add_argument("--agent", default="terminus-2")
    p_a1.add_argument("--tasks", default="all")
    p_a1.add_argument("--limit", type=int, default=None)
    p_a1.add_argument("--max-turns", type=int, default=25)
    p_a1.add_argument("--timeout-sec", type=int, default=3600)
    p_a1.add_argument("--concurrency", type=int, default=4)
    p_a1.add_argument("--docker-image", default="bdfe-open-base:v3.1")
    p_a1.add_argument("--dry-run", action="store_true", help="Build Harbor tasks & inspect CLI without launching Docker")
    p_a1.set_defaults(func=_cmd_run_a1)

    p_sc = sub.add_parser("score", help="Score a Track A0 or Track A1 predictions.jsonl file")
    p_sc.add_argument("--run-dir", required=True)
    p_sc.add_argument("--data-dir", required=True)
    p_sc.add_argument("--pred", default=None)
    p_sc.add_argument("--stage", default="1", choices=["1", "all"])
    p_sc.add_argument("--subset-aware", action="store_true")
    p_sc.set_defaults(func=_cmd_score)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
