"""Automated regression & release-hygiene test suite for `bdfe-open`."""

from __future__ import annotations

import json
import re
from pathlib import Path

from bdfe_open.cli import main as cli_main
from bdfe_open.evaluation.gates import check_protein_backbone_geometry, evaluate_stage1, extract_json_object
from bdfe_open.reporting.scoreboard import load_reference_summary, render_local_to_global_report, render_scoreboard_table
from bdfe_open.runners.track_a1 import build_harbor_tasks
from bdfe_open.schema import NINE_CELLS, PROGRESSION_LEVELS, TASK_ORDER, TASKS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_taxonomy_and_matrix_integrity():
    assert len(TASK_ORDER) == 13
    assert len(TASKS) == 13
    assert sum(t.n_targets for t in TASKS.values()) == 539
    assert len(NINE_CELLS) == 9
    flat_cells = [t for tids in NINE_CELLS.values() for t in tids]
    assert sorted(flat_cells) == sorted(TASK_ORDER)
    flat_prog = [t for _, _, tids in PROGRESSION_LEVELS for t in tids]
    assert sorted(flat_prog) == sorted(TASK_ORDER)


def test_hardened_json_extractor():
    # Exact JSON
    obj, err = extract_json_object('{"window_sequence": "ACGTAC"}')
    assert err is None and obj == {"window_sequence": "ACGTAC"}

    # Quoted braces inside string value
    obj, err = extract_json_object('Note: {"sequence": "ACDE", "note": "a } b { c"}')
    assert err is None and obj["sequence"] == "ACDE"

    # Malformed final fenced block MUST NOT fall back to earlier draft fence
    txt = '```json\n{"sequence": "DRAFT"}\n```\nFinal:\n```json\n{"sequence": "TRUNCATED\n```'
    obj, err = extract_json_object(txt)
    assert obj is None and err is not None and "malformed" in err

    # Must not pick an interior object from a top-level array
    obj, err = extract_json_object('[{"a": 1}, {"b": 2}]')
    assert obj is None and err == "no_json_object_found"


def test_stage1_gates_and_non_string_pdb_guard():
    ok, info = check_protein_backbone_geometry(["not", "a", "string"])  # type: ignore[arg-type]
    assert not ok and info["reason"] == "non_string_or_empty_pdb"

    res = evaluate_stage1("M3", {"design_window_length_bp": 6}, {"window_sequence": "ACGTAC"},
                          {"native_window_sense_seq": "ACGTAA"})
    assert res["stage1_pass"] is True and res["strict_pass"] is True

    res_fail = evaluate_stage1("M1", {"length": 10}, {"sequence": "AAAAAAAAAA"})
    assert res_fail["stage1_pass"] is False and res_fail["failure_category"] == "low_complexity"


def test_harbor_builder_dry_run_includes_m8c_and_airgap(tmp_path: Path):
    data_dir = tmp_path / "data"
    (data_dir / "main").mkdir(parents=True)
    for tid in ("M3", "M7", "M8c"):
        row = {"task_id": tid, "target_id": f"{tid}_001", "minimal_pdb": "ATOM 1 CA ALA A 1 0 0 0"}
        (data_dir / "main" / f"{tid}_public.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    out_tasks = tmp_path / "harbor_tasks"
    mpath = build_harbor_tasks(data_dir=data_dir, tasks_out_dir=out_tasks, tasks_spec="M3,M7,M8c")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["n_tasks"] == 3
    assert manifest["agent_timeout_sec"] == 3600
    assert manifest["network_mode"] == "none"
    toml = (out_tasks / "bdfe_v31_m8c_001" / "task.toml").read_text(encoding="utf-8")
    assert "timeout_sec = 3600" in toml
    assert "allow_internet = false" in toml


def test_cli_smoke_verify_and_report():
    assert cli_main(["smoke"]) == 0
    assert cli_main(["verify"]) == 0
    summary = load_reference_summary()
    sb_txt = render_scoreboard_table(summary)
    assert "GPT-6.3 Astra" in sb_txt and "45.74" in sb_txt and "40.47" in sb_txt
    prog_txt = render_local_to_global_report(summary)
    assert "LOCAL -> GLOBAL PROGRESSION" in prog_txt and "M7 Discontinuous Protein Motif Cliff" in prog_txt
    # Strict pass can never exceed Stage-1 pass
    for key, rows in summary["local_to_global_stage_progression"].items():
        for r in rows:
            assert r["strict_passed"] <= r["stage1_passed"], f"Invariant violated for {key}: {r}"


def test_release_hygiene_zero_internal_paths_or_secrets():
    forbidden = [
        r"/[a-z]+cephfs_",
        r"/taijifs_sz34",
        r"woa\.com",
        r"oa\.com",
        r"monkey_hub",
        r"monkey2",
        r"monkey5",
        r"/root/\.agents/skills/richman",
        r"os\._exit",
    ]
    pat = re.compile("|".join(forbidden))
    scan_dirs = [REPO_ROOT / "src", REPO_ROOT / "configs", REPO_ROOT / "docs", REPO_ROOT / "tests"]
    for sdir in scan_dirs:
        for p in sdir.rglob("*"):
            if not p.is_file() or p.suffix in (".gz", ".png", ".pdf", ".pyc"):
                continue
            if p.name == "test_bdfe_open.py":
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            m = pat.search(text)
            assert m is None, f"Forbidden internal string {m.group(0)!r} found in {p}"
