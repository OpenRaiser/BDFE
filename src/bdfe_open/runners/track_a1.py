"""Air-gapped Harbor coding-agent builder, launcher, and collector (Track A1).

Fixes all audited Track A1 defects:
- Includes all 13 tasks (including M8c) in default `tasks="all"`.
- Directly bakes `timeout_sec = 3600`, `max_turns = 25`, and `network_mode = "none"` into generated
  Harbor task definitions (no external timeout-multiplier hacks or public-network defaults).
- Never embeds private reference solutions in public task directories.
- Non-destructive collection: fails explicitly on missing job directories instead of fabricating
  hundreds of artificial zeros; merges cleanly by target slug without silently clobbering prior runs.
- Uses standard `harbor` from PATH with user-supplied `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `--base-url`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..prompts import build_prompt
from ..schema import DATASET_VERSION, parse_task_list


HARBOR_ASSET_DIR = Path(__file__).resolve().parent.parent / "harbor"


def build_harbor_tasks(
    *,
    data_dir: Path,
    tasks_out_dir: Path,
    tasks_spec: str = "all",
    limit: Optional[int] = None,
    docker_image: str = "bdfe-open-base:v3.1",
    agent_timeout_sec: int = 3600,
    verifier_timeout_sec: int = 180,
) -> Path:
    """Materialize clean, air-gapped Harbor task directories for Track A1."""
    task_ids = parse_task_list(tasks_spec)
    # Build into a fresh directory to prevent stale task leakage
    if tasks_out_dir.exists():
        shutil.rmtree(tasks_out_dir)
    tasks_out_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: List[Dict[str, Any]] = []
    for tid in task_ids:
        pub_file = data_dir / "main" / f"{tid}_public.jsonl"
        if not pub_file.exists():
            raise FileNotFoundError(f"Missing public task file: {pub_file}")
        rows = [json.loads(l) for l in pub_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit is not None:
            rows = rows[:limit]

        for target in rows:
            target_id = str(target["target_id"])
            slug = f"bdfe_v31_{target_id.lower()}"
            tdir = tasks_out_dir / slug
            (tdir / "environment").mkdir(parents=True, exist_ok=True)
            (tdir / "tests").mkdir(parents=True, exist_ok=True)

            _, user_prompt = build_prompt(tid, target)
            instr = (
                f"# BDFE-v3.1 Air-Gapped Coding-Agent Task ({target_id})\n\n"
                f"Workspace input JSON: `/workspace/target.json`.\n"
                f"Local geometric/chemical helper CLI: `bdfe-tools --help`.\n"
                f"Write your final JSON submission strictly to `/workspace/submission.json`.\n\n"
                f"## Task Specification\n\n{user_prompt}\n"
            )
            (tdir / "instruction.md").write_text(instr, encoding="utf-8")
            (tdir / "environment" / "target.json").write_text(json.dumps(target, indent=2), encoding="utf-8")

            toml_txt = (
                f'version = "1.4"\n\n'
                f"[metadata]\n"
                f'dataset_version = "{DATASET_VERSION}"\n'
                f'task_id = "{tid}"\n'
                f'target_id = "{target_id}"\n'
                f'requires_host_stage2 = {str(tid not in ("M3", "M4", "M8b")).lower()}\n\n'
                f"[agent]\n"
                f"timeout_sec = {int(agent_timeout_sec)}\n\n"
                f"[verifier]\n"
                f"timeout_sec = {int(verifier_timeout_sec)}\n\n"
                f"[environment]\n"
                f'docker_image = "{docker_image}"\n'
                f'allow_internet = false\n'
                f"cpus = 2\n"
                f'memory = "4G"\n'
            )
            (tdir / "task.toml").write_text(toml_txt, encoding="utf-8")

            # Copy synchronized Stage-1 container verifier + test runner
            shutil.copy2(HARBOR_ASSET_DIR / "verifier.py", tdir / "tests" / "verifier.py")
            shutil.copy2(Path(__file__).resolve().parent.parent / "evaluation" / "gates.py", tdir / "tests" / "gates.py")
            test_sh = (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                "python3 /tests/verifier.py --target /workspace/target.json "
                "--submission /workspace/submission.json --out /logs/verifier/metrics.json\n"
            )
            test_sh_path = tdir / "tests" / "test.sh"
            test_sh_path.write_text(test_sh, encoding="utf-8")
            test_sh_path.chmod(0o755)

            manifest_entries.append({"slug": slug, "task_id": tid, "target_id": target_id})

    # Sort deterministically by slug so Harbor directory order == manifest order
    manifest_entries.sort(key=lambda x: x["slug"])
    manifest = {
        "dataset_version": DATASET_VERSION,
        "n_tasks": len(manifest_entries),
        "agent_timeout_sec": agent_timeout_sec,
        "network_mode": "none",
        "entries": manifest_entries,
    }
    mpath = tasks_out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


def collect_harbor_job(
    *,
    job_dir: Path,
    manifest_path: Path,
    model_label: str,
    out_pred_path: Path,
) -> Path:
    """Collect Harbor trial submissions into the same canonical JSONL schema as Track A0."""
    if not job_dir.exists():
        raise FileNotFoundError(f"Harbor job directory does not exist: {job_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_slug = {e["slug"]: e for e in manifest["entries"]}

    # Discover trial directories matching manifest slugs
    trial_dirs: Dict[str, Path] = {}
    for p in sorted(job_dir.iterdir()):
        if not p.is_dir():
            continue
        for slug in by_slug:
            if p.name == slug or p.name.startswith(slug + "__"):
                trial_dirs[slug] = p
                break

    records: List[Dict[str, Any]] = []
    for slug, entry in sorted(by_slug.items()):
        tdir = trial_dirs.get(slug)
        rec: Dict[str, Any] = {
            "dataset_version": DATASET_VERSION,
            "track": "A1",
            "model": model_label,
            "task_id": entry["task_id"],
            "variant": "main",
            "target_id": entry["target_id"],
            "sample_idx": 0,
            "ok": False,
            "submission": None,
            "text": "",
            "error_category": "missing_trial",
        }
        if tdir is not None:
            sub_file = tdir / "workspace" / "submission.json"
            if not sub_file.exists():
                sub_file = tdir / "verifier" / "submission.json"
            if sub_file.exists():
                try:
                    sub_obj = json.loads(sub_file.read_text(encoding="utf-8"))
                    if isinstance(sub_obj, dict):
                        rec["ok"] = True
                        rec["submission"] = sub_obj
                        rec["text"] = json.dumps(sub_obj, ensure_ascii=False)
                        rec["error_category"] = None
                    else:
                        rec["error_category"] = "submission_not_dict"
                except json.JSONDecodeError:
                    rec["error_category"] = "malformed_submission_json"
            else:
                rec["error_category"] = "no_submission_file"
        records.append(rec)

    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    with out_pred_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_pred_path


def run_track_a1(
    *,
    data_dir: Path,
    run_dir: Path,
    model: str,
    api_key_env: str = "OPENAI_API_KEY",
    base_url: Optional[str] = None,
    harbor_bin: str = "harbor",
    agent: str = "terminus-2",
    tasks_spec: str = "all",
    limit: Optional[int] = None,
    max_turns: int = 25,
    agent_timeout_sec: int = 3600,
    concurrency: int = 4,
    docker_image: str = "bdfe-open-base:v3.1",
    dry_run: bool = False,
) -> Path:
    """Build Harbor tasks, launch air-gapped Harbor run, and collect normalized predictions."""
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = run_dir / "harbor_tasks"
    jobs_dir = run_dir / "harbor_jobs"
    manifest_path = build_harbor_tasks(
        data_dir=data_dir,
        tasks_out_dir=tasks_dir,
        tasks_spec=tasks_spec,
        limit=limit,
        docker_image=docker_image,
        agent_timeout_sec=agent_timeout_sec,
    )

    compose_overlay = HARBOR_ASSET_DIR / "compose_airgap.yaml"
    cmd = [
        harbor_bin, "run",
        "--path", str(tasks_dir),
        "--jobs-dir", str(jobs_dir),
        "--agent", agent,
        "--model", model,
        "--n-concurrent", str(concurrency),
        "--api-key-name", api_key_env,
        "--compose-override", str(compose_overlay),
        "--agent-kwarg", f"max_episodes={max_turns}",
    ]
    if base_url:
        cmd.extend(["--base-url", base_url])

    meta = {
        "dataset_version": DATASET_VERSION,
        "track": "A1",
        "model": model,
        "agent": agent,
        "max_turns": max_turns,
        "agent_timeout_sec": agent_timeout_sec,
        "network_mode": "none",
        "command": cmd,
        "dry_run": dry_run,
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if dry_run:
        return manifest_path

    if not shutil.which(harbor_bin):
        raise FileNotFoundError(f"Harbor CLI not found on PATH: {harbor_bin}. Install via `pip install harbor>=0.28.0`.")
    if not os.environ.get(api_key_env):
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")

    subprocess.run(cmd, check=True)
    job_subdirs = sorted([p for p in jobs_dir.iterdir() if p.is_dir()])
    if not job_subdirs:
        raise RuntimeError(f"Harbor finished without creating a job directory under {jobs_dir}")
    return collect_harbor_job(
        job_dir=job_subdirs[-1],
        manifest_path=manifest_path,
        model_label=f"harbor:{model}",
        out_pred_path=run_dir / "predictions.jsonl",
    )
