#!/usr/bin/env python3
"""Container-side local geometric & chemical validation CLI (`bdfe-tools`).

Provides only deterministic Stage-1 local checks (backbone geometry, sequence complexity,
RDKit SMILES/SDF validity). Contains NO neural structure predictors or docking oracles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/bdfe")
import gates  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bdfe-tools", description="BDFE local Stage-1 validation helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Run Stage-1 local geometry/chemistry check on a submission JSON")
    p_chk.add_argument("--target", type=Path, default=Path("/workspace/target.json"))
    p_chk.add_argument("--submission", type=Path, default=Path("/workspace/submission.json"))

    args = ap.parse_args(argv)
    if args.cmd == "check":
        target = json.loads(args.target.read_text(encoding="utf-8"))
        sub_obj = json.loads(args.submission.read_text(encoding="utf-8"))
        res = gates.evaluate_stage1(target["task_id"], target, sub_obj, private_ref=None)
        print(json.dumps(res, indent=2))
        return 0 if res.get("stage1_pass") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
