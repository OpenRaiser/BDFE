#!/usr/bin/env python3.12
"""Run exact v3.1 Stage-1 M7 geometry checks on B2 prospective explicit-global Astra predictions
and pack all Stage-1 passing candidates for 4-GPU ESMFold + Protenix-v1 scoring.
"""
import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path("<BDFE_ROOT>")
sys.path.insert(0, str(ROOT))
from bdfe.eval.gates import (
    extract_json_object,
    check_polymer_sequence_gate,
    check_protein_backbone_geometry,
    parse_pdb_backbone,
)


def kabsch_rmsd_so3(P: np.ndarray, Q: np.ndarray) -> float:
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    cP, cQ = P.mean(0), Q.mean(0)
    P0, Q0 = P - cP, Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    diff = P0 @ R.T - Q0
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

PRED_FILE = ROOT / "outputs/m7_prospective_b2/trackA_m7_prospective_gpt-6.3-astra_M7.jsonl"
PUB_FILE = ROOT / "data/mvp9_v2/main/M7_public.jsonl"
STAGE1_OUT = ROOT / "outputs/m7_prospective_b2/b2_stage1_eval.json"
BUNDLE_OUT = pathlib.Path("<BDFE_PATH>")


def main():
    pubs = {r["target_id"]: r for r in (json.loads(l) for l in PUB_FILE.read_text().splitlines() if l.strip())}
    motifs = {}
    for tid, pub in pubs.items():
        m_bb = parse_pdb_backbone(pub["motif_minimal_pdb"], single_chain_only=False)
        motifs[tid] = np.array([am["CA"] for _, am in m_bb], dtype=np.float64).tolist()

    # Keep the latest ok=True record per (target_id, sample_idx) across all round files; if none ok, keep latest error
    best = {}
    for pfile in sorted((ROOT / "outputs/m7_prospective_b2").glob("trackA_m7_prospective_gpt-6.3-astra_M7*.jsonl")):
        for ln in pfile.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = (r["target_id"], r["sample_idx"])
            if k not in best or (r.get("ok") and not best[k].get("ok")) or r.get("ok"):
                best[k] = r

    stage1_rows = []
    bundle_items = []
    for tid in sorted(pubs.keys()):
        pub = pubs[tid]
        lo, hi = pub["scaffold_length_range"]
        n_m = len(pub["motif_residues_ordered"])
        motif_ca = np.array(motifs[tid], dtype=np.float64)
        for sidx in range(4):
            rec = best.get((tid, sidx))
            res = {"target_id": tid, "sample_idx": sidx, "api_ok": bool(rec and rec.get("ok")), "stage1_pass": False}
            if not rec or not rec.get("ok"):
                res["fail_reason"] = "api_error"
                stage1_rows.append(res)
                continue
            obj = extract_json_object(rec.get("text", ""))
            if not isinstance(obj, dict):
                res["fail_reason"] = "json_parse_fail"
                stage1_rows.append(res)
                continue
            seq = obj.get("sequence", "")
            pdb = obj.get("pdb", "")
            placed = obj.get("motif_placement_1based")
            valid_placed = (
                isinstance(placed, list)
                and len(placed) == n_m
                and all(type(x) is int and x >= 1 for x in placed)
                and len(set(placed)) == n_m
            )
            if not isinstance(seq, str):
                seq_clean, ok_s, sinfo = "", False, {"clean_seq": "", "length": 0, "low_complexity_flag": True}
            else:
                seq_clean = "".join(c for c in seq.upper() if c.isalpha())
                ok_s, sinfo = check_polymer_sequence_gate(seq_clean, len(seq_clean), "protein")
            len_ok = (lo <= len(seq_clean) <= hi) and ok_s and (not sinfo["low_complexity_flag"])
            ok_g, ginfo = check_protein_backbone_geometry(pdb, (len(seq_clean), len(seq_clean)), check_chirality=True) if len_ok else (False, {"reason": "seq_invalid"})
            motif_id_ok = False
            if len_ok and valid_placed and max(placed) <= len(seq_clean):
                expected_str = pub["motif_residues_ordered"]
                seg_lens = pub["motif_segment_lengths"]
                id_match = all(seq_clean[p - 1] == aa for p, aa in zip(placed, expected_str))
                seg_ok = True
                off = 0
                seg_spans = []
                for sl in seg_lens:
                    seg_p = placed[off : off + sl]
                    if any(seg_p[k + 1] != seg_p[k] + 1 for k in range(sl - 1)):
                        seg_ok = False
                    seg_spans.append((seg_p[0], seg_p[-1]))
                    off += sl
                for ia in range(len(seg_spans)):
                    for ib in range(ia + 1, len(seg_spans)):
                        if not (seg_spans[ia][1] + 1 < seg_spans[ib][0] or seg_spans[ib][1] + 1 < seg_spans[ia][0]):
                            seg_ok = False
                motif_id_ok = id_match and seg_ok
            sub_motif_ok = False
            sub_m_rmsd = None
            gen_ca = None
            if ok_g and motif_id_ok:
                gen_bb = parse_pdb_backbone(pdb, single_chain_only=True)
                gen_ca = np.array([am["CA"] for _, am in gen_bb], dtype=np.float64)
                sub_m_rmsd = float(kabsch_rmsd_so3(np.array([gen_ca[x - 1] for x in placed]), motif_ca))
                sub_motif_ok = (sub_m_rmsd <= 1.5)
            s1_ok = bool(len_ok and motif_id_ok and ok_g and sub_motif_ok)
            res.update({
                "len_in_range": len_ok,
                "geom_ok": ok_g,
                "motif_id_preserved": motif_id_ok,
                "submitted_motif_ca_rmsd": round(sub_m_rmsd, 3) if sub_m_rmsd is not None else None,
                "submitted_motif_ok": sub_motif_ok,
                "stage1_pass": s1_ok,
                "seq_len": len(seq_clean),
                "completion_tokens": (rec.get("usage") or {}).get("completion_tokens"),
                "latency_sec": rec.get("latency_sec"),
            })
            if not s1_ok:
                if not len_ok: res["fail_reason"] = "len_or_seq"
                elif not ok_g: res["fail_reason"] = f"geom:{ginfo.get('reason')}"
                elif not motif_id_ok: res["fail_reason"] = "motif_id_or_seg"
                else: res["fail_reason"] = "sub_motif_rmsd"
            else:
                bundle_items.append({
                    "key": f"{tid}_s{sidx}",
                    "target_id": tid,
                    "sample_idx": sidx,
                    "seq": seq_clean,
                    "placed": placed,
                    "gen_ca": gen_ca.tolist(),
                    "submitted_motif_ca_rmsd": round(sub_m_rmsd, 3),
                })
            stage1_rows.append(res)

    STAGE1_OUT.write_text(json.dumps(stage1_rows, indent=2))
    BUNDLE_OUT.write_text(json.dumps({"motifs": motifs, "items": bundle_items}))
    by_t = {}
    for r in stage1_rows:
        by_t.setdefault(r["target_id"], []).append(r)
    t_s1 = sum(1 for v in by_t.values() if any(x["stage1_pass"] for x in v))
    t_s1_p1 = sum(1 for v in by_t.values() if v[0]["stage1_pass"])
    n_api = sum(1 for r in stage1_rows if r["api_ok"])
    print(f"Total={len(stage1_rows)} api_ok={n_api} stage1_cand_pass={len(bundle_items)} stage1_target_p4={t_s1}/44 stage1_target_p1={t_s1_p1}/44")
    print(f"Wrote {STAGE1_OUT} and {BUNDLE_OUT}")


if __name__ == "__main__":
    main()
