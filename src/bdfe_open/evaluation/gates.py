"""Hardened JSON extraction and Stage-1 validity / geometry / chemistry gates.

Key audit fixes applied:
- String-aware JSON object scanner (respects quoted braces and backslash escapes; never picks
  an interior object out of a top-level JSON array or falls back to an earlier stale fence when
  the final submission block is malformed).
- Strict `isinstance(pdb_text, str)` guard before PDB parsing (fixes the `non_string_pdb` bug).
- Uniform `stage1_pass` boolean returned across all 13 tasks for Local->Global progression reporting.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
RNA4 = set("ACGU")
DNA4 = set("ACGT")


def extract_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract a top-level JSON dict from model output with string-aware scanning.

    Precedence:
    1. Exact raw JSON dict.
    2. Final ```json ... ``` (or ``` ... ```) fenced block — if the final fenced block is
       malformed, fail explicitly rather than silently accepting an earlier draft block.
    3. Final balanced top-level `{...}` object using a string/escape-aware forward scanner.
    """
    if not isinstance(text, str) or not text.strip():
        return None, "empty_output"

    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            return (obj, None) if isinstance(obj, dict) else (None, "not_a_dict")
        except json.JSONDecodeError:
            pass

    fences = list(re.finditer(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE))
    if fences:
        last_body = fences[-1].group(1).strip()
        try:
            obj = json.loads(last_body)
            return (obj, None) if isinstance(obj, dict) else (None, "fenced_not_a_dict")
        except json.JSONDecodeError as exc:
            return None, f"malformed_final_json_fence: {exc.msg}"

    # String-aware forward scan collecting top-level {...} spans (skipping [...] top-level arrays)
    objs: List[str] = []
    in_str = False
    esc = False
    brace_depth = 0
    bracket_depth = 0
    start_idx = -1

    for idx, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[" and brace_depth == 0:
            bracket_depth += 1
        elif ch == "]" and brace_depth == 0 and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == "{" and bracket_depth == 0:
            if brace_depth == 0:
                start_idx = idx
            brace_depth += 1
        elif ch == "}" and bracket_depth == 0 and brace_depth > 0:
            brace_depth -= 1
            if brace_depth == 0 and start_idx >= 0:
                objs.append(s[start_idx : idx + 1])
                start_idx = -1

    if not objs:
        return None, "no_json_object_found"
    try:
        obj = json.loads(objs[-1])
        return (obj, None) if isinstance(obj, dict) else (None, "not_a_dict")
    except json.JSONDecodeError as exc:
        return None, f"malformed_json: {exc.msg}"


def shannon_entropy_bits(seq: str) -> float:
    if not seq:
        return 0.0
    n = len(seq)
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def max_homopolymer_run(seq: str) -> int:
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def parse_pdb_backbone(pdb_text: str) -> Tuple[List[Dict[str, Tuple[float, float, float]]], Optional[str]]:
    """Parse protein backbone atoms (N, CA, C, O) from a PDB string with strict type guards."""
    if not isinstance(pdb_text, str) or not pdb_text.strip():
        return [], "non_string_or_empty_pdb"
    residues: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float]]] = {}
    order: List[Tuple[str, str]] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if len(line) < 54:
            continue
        atom = line[12:16].strip()
        if atom not in ("N", "CA", "C", "O"):
            continue
        chain = line[21:22].strip() or "A"
        resseq = line[22:27].strip()
        key = (chain, resseq)
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            return [], "malformed_pdb_coords"
        if key not in residues:
            residues[key] = {}
            order.append(key)
        residues[key][atom] = xyz
    out = [residues[k] for k in order if all(a in residues[k] for a in ("N", "CA", "C"))]
    if not out:
        return [], "no_complete_backbone_residues"
    return out, None


def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def check_protein_backbone_geometry(pdb_text: str) -> Tuple[bool, Dict[str, Any]]:
    """Stage-1 peptide geometry screen: C-N [1.15, 1.55] A, CA-CA [2.8, 4.3] A, zero CA clashes."""
    res, err = parse_pdb_backbone(pdb_text)
    if err:
        return False, {"reason": err}
    bad_cn = 0
    bad_caca = 0
    for i in range(len(res) - 1):
        cn = _dist(res[i]["C"], res[i + 1]["N"])
        cc = _dist(res[i]["CA"], res[i + 1]["CA"])
        if not (1.15 <= cn <= 1.55):
            bad_cn += 1
        if not (2.8 <= cc <= 4.3):
            bad_caca += 1
    clashes = 0
    for i in range(len(res)):
        for j in range(i + 2, len(res)):
            if _dist(res[i]["CA"], res[j]["CA"]) < 2.8:
                clashes += 1
    ok = (bad_cn == 0) and (bad_caca == 0) and (clashes == 0)
    return ok, {"n_res": len(res), "bad_cn": bad_cn, "bad_caca": bad_caca, "ca_clashes": clashes}


def evaluate_stage1(task_id: str, target: Dict[str, Any], submission: Dict[str, Any],
                    private_ref: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run deterministic Stage-1 validity/geometry/chemistry checks for a parsed JSON submission."""
    if not isinstance(submission, dict):
        return {"stage1_pass": False, "stage2_required": task_id not in ("M3", "M4", "M8b"),
                "strict_pass": False, "failure_category": "invalid_json"}

    if task_id == "M3":
        seq = str(submission.get("window_sequence", "")).strip().upper()
        exp_len = int(target.get("design_window_length_bp", 6))
        if len(seq) != exp_len or any(c not in DNA4 for c in seq):
            return {"stage1_pass": False, "stage2_required": False, "strict_pass": False,
                    "failure_category": "invalid_dna_window"}
        if private_ref and "native_window_sense_seq" in private_ref:
            native = str(private_ref["native_window_sense_seq"]).strip().upper()
            matches = sum(a == b for a, b in zip(seq, native))
            passed = matches >= 3
            return {"stage1_pass": True, "stage2_required": False, "strict_pass": passed,
                    "failure_category": None if passed else "low_dna_recovery",
                    "metrics": {"dna_matches": matches, "dna_length": exp_len}}
        return {"stage1_pass": True, "stage2_required": False, "strict_pass": None,
                "failure_category": "missing_private_ref"}

    if task_id == "M1":
        seq = str(submission.get("sequence", "")).strip().upper()
        exp_len = int(target.get("length", 0))
        if exp_len and len(seq) != exp_len:
            return {"stage1_pass": False, "stage2_required": True, "strict_pass": False,
                    "failure_category": "length_mismatch"}
        if not seq or any(c not in AA20 for c in seq):
            return {"stage1_pass": False, "stage2_required": True, "strict_pass": False,
                    "failure_category": "invalid_aa"}
        ent = shannon_entropy_bits(seq)
        max_frac = max(Counter(seq).values()) / len(seq)
        ok = (ent >= 2.0) and (max_frac <= 0.50)
        return {"stage1_pass": ok, "stage2_required": True, "strict_pass": False if not ok else None,
                "failure_category": None if ok else "low_complexity",
                "metrics": {"entropy_bits": round(ent, 3), "max_aa_frac": round(max_frac, 3)}}

    if task_id == "M2":
        seq = str(submission.get("sequence", "")).strip().upper().replace("T", "U")
        exp_len = int(target.get("length", 0))
        if exp_len and len(seq) != exp_len:
            return {"stage1_pass": False, "stage2_required": True, "strict_pass": False,
                    "failure_category": "length_mismatch"}
        if not seq or any(c not in RNA4 for c in seq):
            return {"stage1_pass": False, "stage2_required": True, "strict_pass": False,
                    "failure_category": "invalid_rna"}
        ent = shannon_entropy_bits(seq)
        max_frac = max(Counter(seq).values()) / len(seq)
        run = max_homopolymer_run(seq)
        ok = (ent >= 1.0) and (max_frac < 0.70) and (run <= 7)
        return {"stage1_pass": ok, "stage2_required": True, "strict_pass": False if not ok else None,
                "failure_category": None if ok else "low_complexity",
                "metrics": {"entropy_bits": round(ent, 3), "max_base_frac": round(max_frac, 3), "max_run": run}}

    if task_id in ("M5", "M6", "M7", "M8a", "M8c"):
        pdb_key = "binder_pdb" if task_id == "M8a" else ("cdr3_pdb" if task_id == "M8c" else "pdb")
        pdb_val = submission.get(pdb_key)
        ok, info = check_protein_backbone_geometry(pdb_val)
        return {"stage1_pass": ok, "stage2_required": True, "strict_pass": False if not ok else None,
                "failure_category": None if ok else f"geom_{info.get('reason', 'violation')}",
                "metrics": info}

    if task_id in ("M4", "M8b", "M11"):
        smi = submission.get("smiles")
        sdf = submission.get("sdf")
        if task_id == "M4" and (not isinstance(smi, str) or not smi.strip()):
            return {"stage1_pass": False, "stage2_required": False, "strict_pass": False,
                    "failure_category": "missing_smiles"}
        if task_id in ("M8b", "M11") and (not isinstance(sdf, str) or "M  END" not in sdf):
            return {"stage1_pass": False, "stage2_required": task_id == "M11", "strict_pass": False,
                    "failure_category": "invalid_sdf"}
        try:
            from rdkit import Chem
            if smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    return {"stage1_pass": False, "stage2_required": task_id == "M11", "strict_pass": False,
                            "failure_category": "rdkit_invalid_smiles"}
            if sdf:
                mol3d = Chem.MolFromMolBlock(sdf, sanitize=True)
                if mol3d is None:
                    return {"stage1_pass": False, "stage2_required": task_id == "M11", "strict_pass": False,
                            "failure_category": "rdkit_invalid_sdf"}
        except ImportError:
            pass
        return {"stage1_pass": True, "stage2_required": task_id == "M11", "strict_pass": None,
                "failure_category": None}

    if task_id in ("M9", "M10"):
        pdb_val = submission.get("pdb")
        ok = isinstance(pdb_val, str) and ("ATOM" in pdb_val) and ("C4'" in pdb_val)
        return {"stage1_pass": ok, "stage2_required": True, "strict_pass": False if not ok else None,
                "failure_category": None if ok else "invalid_rna_pdb"}

    return {"stage1_pass": False, "stage2_required": True, "strict_pass": False,
            "failure_category": "unknown_task"}
