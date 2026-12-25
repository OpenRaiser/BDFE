"""Single-model zero-tool runner (Track A0) with strict first-attempt semantics and safe resume."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..client import LLMClient, ProviderConfig
from ..prompts import build_prompt
from ..schema import DATASET_VERSION, parse_task_list


def _prompt_digest(sys_p: str, usr_p: str, model: str, max_tok: int, temp: Optional[float], effort: Optional[str]) -> str:
    blob = json.dumps([sys_p, usr_p, model, max_tok, temp, effort], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _load_existing_keys(pred_path: Path) -> Set[Tuple[str, str, int, str]]:
    done: Set[Tuple[str, str, int, str]] = set()
    if not pred_path.exists():
        return done
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((str(r["task_id"]), str(r["target_id"]), int(r["sample_idx"]), str(r.get("config_hash", ""))))
    return done


def run_track_a0(
    *,
    data_dir: Path,
    run_dir: Path,
    provider_cfg: ProviderConfig,
    tasks_spec: str = "all",
    k: int = 4,
    limit: Optional[int] = None,
    max_output_tokens: int = 32768,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    concurrency: int = 4,
    explicit_global_m7: bool = False,
) -> Path:
    """Execute single-model Track A0 across requested tasks and write `run_dir/predictions.jsonl`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"
    task_ids = parse_task_list(tasks_spec)

    jobs: List[Dict[str, Any]] = []
    for tid in task_ids:
        pub_file = data_dir / "main" / f"{tid}_public.jsonl"
        if not pub_file.exists():
            raise FileNotFoundError(f"Missing public task file: {pub_file}")
        rows = [json.loads(l) for l in pub_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit is not None:
            rows = rows[:limit]
        for target in rows:
            sys_p, usr_p = build_prompt(tid, target, explicit_global_m7=explicit_global_m7)
            chash = _prompt_digest(sys_p, usr_p, provider_cfg.model, max_output_tokens, temperature, reasoning_effort)
            for sidx in range(k):
                jobs.append({
                    "task_id": tid,
                    "target_id": target["target_id"],
                    "sample_idx": sidx,
                    "sys_prompt": sys_p,
                    "user_prompt": usr_p,
                    "config_hash": chash,
                })

    done_keys = _load_existing_keys(pred_path)
    pending = [j for j in jobs if (j["task_id"], j["target_id"], j["sample_idx"], j["config_hash"]) not in done_keys]

    meta = {
        "dataset_version": DATASET_VERSION,
        "track": "A0",
        "provider_type": provider_cfg.provider_type,
        "model": provider_cfg.model,
        "tasks": task_ids,
        "k": k,
        "total_jobs": len(jobs),
        "resumed_completed": len(jobs) - len(pending),
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "explicit_global_m7": explicit_global_m7,
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not pending:
        return pred_path

    client = LLMClient(provider_cfg)
    write_lock = threading.Lock()

    def _exec(job: Dict[str, Any]) -> Dict[str, Any]:
        res = client.complete(
            job["sys_prompt"],
            job["user_prompt"],
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return {
            "dataset_version": DATASET_VERSION,
            "track": "A0",
            "model": provider_cfg.model,
            "task_id": job["task_id"],
            "variant": "main",
            "target_id": job["target_id"],
            "sample_idx": job["sample_idx"],
            "config_hash": job["config_hash"],
            "ok": res.ok,
            "text": res.text,
            "finish_reason": res.finish_reason,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "elapsed_sec": res.elapsed_sec,
            "error_category": res.error_category,
            "error_message": res.error_message,
        }

    # Ensure clean trailing newline before appending
    if pred_path.exists() and pred_path.stat().st_size > 0:
        raw = pred_path.read_bytes()
        if not raw.endswith(b"\n"):
            with pred_path.open("ab") as fh:
                fh.write(b"\n")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(_exec, j) for j in pending]
        with pred_path.open("a", encoding="utf-8") as fh:
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with write_lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()

    return pred_path
