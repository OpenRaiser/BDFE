#!/usr/bin/env python3
"""Synchronized container-side Stage-1 verifier for Harbor trials.

Uses the exact same `gates.py` implementation as the host evaluator so container and host
Stage-1 semantics never drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = json.loads(args.target.read_text(encoding="utf-8"))
    if not args.submission.exists():
        res = {"parseable": False, "stage1_pass": False, "failure_category": "no_submission_file"}
    else:
        try:
            sub_obj = json.loads(args.submission.read_text(encoding="utf-8"))
            if not isinstance(sub_obj, dict):
                res = {"parseable": False, "stage1_pass": False, "failure_category": "submission_not_dict"}
            else:
                s1 = gates.evaluate_stage1(target["task_id"], target, sub_obj, private_ref=None)
                res = {"parseable": True, **s1}
        except json.JSONDecodeError:
            res = {"parseable": False, "stage1_pass": False, "failure_category": "malformed_submission_json"}

    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
