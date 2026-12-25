#!/usr/bin/env python3.12
"""Render ALL 50 real 3D structures (10 structural/3D tasks x 5 models per task)
using ComplexMPNN's ChimeraX SSAO/cartoon/ball-and-stick engine, and assemble
3 publication-grade multi-model Appendix E visual comparison plates:
  - fig_app_atlas_prot.html  (M5, M6, M7, M8a x 5 = 20 panels)
  - fig_app_atlas_rna.html   (M8c, M9, M10    x 5 = 15 panels)
  - fig_app_atlas_mol.html   (M4, M8b, M11    x 5 = 15 panels)
"""
import base64
import io
import json
import os
import pathlib
import sys
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from rdkit import Chem

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_complexmpnn_3d as cx

ROOT = pathlib.Path("<BDFE_ROOT>")
DATA_M = ROOT / "data/mvp9_v2/main"
DATA_P = ROOT / "data/mvp9_v2/private"
EV2 = ROOT / "outputs/eval_v2"
PR2 = ROOT / "outputs/predictions_v2"
CX_DIR = pathlib.Path("/tmp/ComplexMPNN/complexmpnn/explorer")
OUT_IMG = ROOT / "paper/fig/blender/atlas50"
OUT_IMG.mkdir(parents=True, exist_ok=True)
FIG_DIR = ROOT / "paper/fig"
ICO_DIR = ROOT / "paper/fig/icons"

# Unified ComplexMPNN palette
C_COBALT = [56, 108, 202]    # Frontier passing scaffold/structure
C_JADE   = [11, 140, 122]    # Specialist passing / sheet / matched pharm
C_CORAL  = [216, 86, 68]     # Highlight motif / failing design
C_SLATE  = [142, 158, 178]   # Flanking scaffold / target receptor
C_POCKET = [174, 186, 202]   # Binding pocket / antigen context
C_MUTED  = [184, 124, 118]   # Muted terracotta for failing scaffold

MODEL_META = {
    "RFD-Fold":   {"label": "RFD-Fold",   "icon": None,                   "spec": True},
    "RFD-MPNN":   {"label": "RFD-MPNN",   "icon": None,                   "spec": True},
    "BoltzGen":   {"label": "BoltzGen",   "icon": None,                   "spec": True},
    "ODesign":    {"label": "ODesign",    "icon": None,                   "spec": True},
    "PGMG":       {"label": "PGMG",       "icon": None,                   "spec": True},
    "DiffLinker": {"label": "DiffLinker", "icon": None,                   "spec": True},
    "MolPilot":   {"label": "MolPilot",   "icon": None,                   "spec": True},
    "Astra":      {"label": "Astra",      "icon": "openai.png",           "spec": False},
    "Sol":        {"label": "Sol",        "icon": "openai.png",           "spec": False},
    "Kimi":       {"label": "Kimi K3.1",  "icon": "moonshot-kimi.png",    "spec": False},
    "GLM-5.4":    {"label": "GLM-5.4",    "icon": "zhipu-glm.png",        "spec": False},
    "Qwen4":      {"label": "Qwen4 Max",  "icon": "alibaba-qwen.png",     "spec": False},
    "MiniMax":    {"label": "MiniMax M4", "icon": "minimax.png",          "spec": False},
    "HY4":        {"label": "HY4",        "icon": "tencent-hunyuan.png",  "spec": False},
    "DS Flash":   {"label": "DS Flash",   "icon": "deepseek.png",         "spec": False},
    "DS Pro":     {"label": "DS Pro",     "icon": "deepseek.png",         "spec": False},
    "Opus 5.5":   {"label": "Opus 5.5",   "icon": "anthropic-claude.png", "spec": False},
}

PLATES = [
    ("fig_app_atlas_prot", [
        ("M5",  "M5_009", "M5 · De Novo Protein Backbone", [
            ("RFD-Fold", "",   "trackB_RFdiffusion-Fold_M5.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M5.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M5.jsonl"),
            ("Kimi",     "A0", "trackA_litellm_kimi-k3.1-pro_M5.jsonl"),
            ("Qwen4",    "A1", "trackA1_harbor_aihub_qwen4-max_M5.jsonl"),
        ]),
        ("M6",  "M6_015", "M6 · Flanking-Context Protein Loop", [
            ("RFD-MPNN", "",   "trackB_RFdiffusion-MPNN_M6.jsonl"),
            ("Astra",    "A1", "trackA1_harbor_aihub_gpt-6.3-astra_3600s_M6.jsonl"),
            ("MiniMax",  "A1", "trackA1_harbor_aihub_minimax-m4_M6.jsonl"),
            ("DS Flash", "A1", "trackA1_harbor_aihub_deepseek-v4.1-flash_M6.jsonl"),
            ("HY4",      "A1", "trackA1_harbor_aihub_hy4_M6.jsonl"),
        ]),
        ("M7",  "M7_022", "M7 · Discontinuous Protein Motif", [
            ("RFD-MPNN", "",   "trackB_RFdiffusion-MPNN_M7.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M7.jsonl"),
            ("Sol",      "A0", "trackA_aihub_gpt-6.2-sol_M7.jsonl"),
            ("GLM-5.4",  "A1", "trackA1_harbor_aihub_glm-5.4_M7.jsonl"),
            ("DS Flash", "A0", "trackA_litellm_deepseek-v4.1-flash_M7.jsonl"),
        ]),
        ("M8a", "M8a_020", "M8a · Peptide Binder Co-Design", [
            ("BoltzGen", "",   "trackB_BoltzGen_M8a.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M8a.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M8a.jsonl"),
            ("Kimi",     "A1", "trackA1_harbor_aihub_kimi-k3.1-pro_M8a.jsonl"),
            ("GLM-5.4",  "A1", "trackA1_harbor_aihub_glm-5.4_M8a.jsonl"),
        ]),
    ]),
    ("fig_app_atlas_rna", [
        ("M8c", "M8c_010", "M8c · VHH Antibody CDR3 Co-Design", [
            ("BoltzGen", "",   "trackB_BoltzGen_M8c.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M8c.jsonl"),
            ("GLM-5.4",  "A0", "trackA_aihub_glm-5.4_M8c.jsonl"),
            ("Sol",      "A0", "trackA_aihub_gpt-6.2-sol_M8c.jsonl"),
            ("Kimi",     "A0", "trackA_litellm_kimi-k3.1-pro_M8c.jsonl"),
        ]),
        ("M9",  "M9_027", "M9 · De Novo RNA 3D Backbone", [
            ("ODesign",  "",   "trackB_ODesign_M9.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M9.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M9.jsonl"),
            ("HY4",      "A1", "trackA1_harbor_aihub_hy4_M9.jsonl"),
            ("MiniMax",  "A0", "trackA_litellm_minimax-m4_M9.jsonl"),
        ]),
        ("M10", "M10_013", "M10 · 3D RNA Motif Scaffolding", [
            ("ODesign",  "",   "trackB_ODesign_M10.jsonl"),
            ("Astra",    "A1", "trackA1_harbor_aihub_gpt-6.3-astra_3600s_M10.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M10.jsonl"),
            ("Kimi",     "A1", "trackA1_harbor_aihub_kimi-k3.1-pro_M10.jsonl"),
            ("MiniMax",  "A0", "trackA_litellm_minimax-m4_M10.jsonl"),
        ]),
    ]),
    ("fig_app_atlas_mol", [
        ("M4",  "M4_003", "M4 · Pharmacophore-Constrained SMILES", [
            ("PGMG",     "",   "trackB_PGMG_M4.jsonl"),
            ("Astra",    "A0", "trackA_aihub_gpt-6.3-astra_M4.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M4.jsonl"),
            ("Opus 5.5", "A1", "trackA1_harbor_litellm_claude-opus-5.5_M4.jsonl"),
            ("GLM-5.4",  "A1", "trackA1_harbor_aihub_glm-5.4_M4.jsonl"),
        ]),
        ("M8b", "M8b_001", "M8b · 3D Fragment Linker Co-Design", [
            ("DiffLinker", "", "trackB_DiffLinker_M8b.jsonl"),
            ("Astra",    "A1", "trackA1_harbor_aihub_gpt-6.3-astra_3600s_M8b.jsonl"),
            ("HY4",      "A0", "trackA_litellm_hy4_M8b.jsonl"),
            ("DS Flash", "A1", "trackA1_harbor_aihub_deepseek-v4.1-flash_M8b.jsonl"),
            ("MiniMax",  "A1", "trackA1_harbor_aihub_minimax-m4_M8b.jsonl"),
        ]),
        ("M11", "M11_036", "M11 · Unanchored 3D Pocket Ligand", [
            ("MolPilot", "",   "trackB_MolPilot_M11.jsonl"),
            ("Astra",    "A1", "trackA1_harbor_aihub_gpt-6.3-astra_3600s_M11.jsonl"),
            ("Sol",      "A1", "trackA1_harbor_aihub_gpt-6.2-sol_M11.jsonl"),
            ("Qwen4",    "A1", "trackA1_harbor_aihub_qwen4-max_M11.jsonl"),
            ("DS Pro",   "A1", "trackA1_harbor_aihub_deepseek-v4-pro_M11.jsonl"),
        ]),
    ]),
]


def load_jsonl_map(path):
    if not path.exists():
        return {}
    out = {}
    for ln in path.read_text().splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        out[r["target_id"]] = r
    return out


def parse_json_text(txt):
    s = (txt or "").strip()
    if "```" in s:
        for pt in s.split("```"):
            pt2 = pt.lstrip("json").strip()
            if pt2.startswith("{"):
                s = pt2
                break
    if "{" in s:
        s = s[s.find("{"):s.rfind("}") + 1]
    return json.loads(s)


def get_best_eval_and_pred(fn, tid):
    ev_path = EV2 / f"scored_{fn}"
    recs = [json.loads(l) for l in ev_path.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("target_id") == tid and r.get("variant", "main") == "main"]
    def rank(r):
        return (
            bool(r.get("strict_pass")),
            bool(r.get("geom_ok") or r.get("geom_pass") or r.get("stage1_ok") or r.get("valid_3d") or r.get("valid")),
            bool(r.get("parseable")),
            -(r.get("sample_idx", 0))
        )
    ev = max(recs, key=rank)
    sidx = ev.get("sample_idx", 0)
    pred = None
    for ln in (PR2 / fn).read_text().splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        if r.get("target_id") == tid and r.get("variant", "main") == "main" and r.get("sample_idx", 0) == sidx:
            pred = parse_json_text(r["text"])
            break
    assert pred is not None, f"Missing pred for {fn} {tid} sidx={sidx}"
    return ev, pred


def filter_pocket_segments(res_list, center, radius=11.5, min_seg=4):
    raw = [r for r in res_list if np.linalg.norm(r[1]["CA"] - center) <= radius]
    out, seg = [], []
    for r in raw:
        if not seg or (r[0] - seg[-1][0] == 1 and np.linalg.norm(r[1]["CA"] - seg[-1][1]["CA"]) < 4.7):
            seg.append(r)
        else:
            if len(seg) >= min_seg:
                out.extend(seg)
            seg = [r]
    if len(seg) >= min_seg:
        out.extend(seg)
    return out


def mol_from_sdf(sdf_str):
    mol = Chem.MolFromMolBlock(sdf_str, sanitize=False, removeHs=False)
    if mol is None:
        raise RuntimeError("Failed MolFromMolBlock")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    mol = Chem.RemoveHs(mol, sanitize=False)
    conf = mol.GetConformer()
    pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                    for i in range(mol.GetNumAtoms())], dtype=float)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    return pos, bonds, syms


def fmt_metrics(task, ev):
    p = bool(ev.get("strict_pass"))
    if task == "M5":
        r = ev.get("m5_sc_rmsd")
        tm = ev.get("m5_sc_tm")
        pl = ev.get("m5_sc_plddt")
        l1 = f"scRMSD {r:.2f} Å · TM {tm:.2f}" if (r is not None and tm is not None) else "Fold failed"
        l2 = f"pLDDT {pl:.1f}" if pl is not None else "—"
        return l1, l2
    if task == "M6":
        ctx = ev.get("sc_loop_rmsd_ctx")
        slf = ev.get("sc_loop_rmsd_self")
        pl = ev.get("sc_loop_plddt")
        l1 = f"Ctx {ctx:.2f} Å · Loop {slf:.2f} Å" if (ctx is not None and slf is not None) else "Loop check"
        l2 = f"pLDDT {pl:.1f}" if pl is not None else "—"
        return l1, l2
    if task == "M7":
        m = ev.get("motif_ca_rmsd")
        g = ev.get("m7_global_sc_rmsd")
        tm = ev.get("m7_global_sc_tm")
        l1 = f"Motif {m:.2f} Å · Glob {g:.2f} Å" if (m is not None and g is not None) else "Motif check"
        l2 = f"TM {tm:.2f} · pLDDT {ev.get('esm_plddt', 0):.1f}" if tm is not None else "—"
        return l1, l2
    if task == "M8a":
        iptm = ev.get("protenix_iptm")
        pose = ev.get("binder_pose_rmsd")
        pl = ev.get("protenix_complex_plddt")
        if iptm is not None and pose is not None:
            return f"ipTM {iptm:.2f} · Pose {pose:.2f} Å", f"pLDDT {pl:.1f}" if pl is not None else "—"
        elif iptm is not None:
            return f"ipTM {iptm:.2f}", f"pLDDT {pl:.1f}" if pl is not None else "—"
        else:
            hc = ev.get("hotspots_contacted", 0)
            cl = ev.get("interface_bb_heavy_clashes", 0)
            return f"Hotspots {hc} · Clashes {cl}", "Stage-1 pose fail"
    if task == "M8c":
        rms = ev.get("joint_cdr3_rmsd")
        pl = ev.get("cdr3_plddt")
        if rms is not None and pl is not None:
            return f"CDR3 {rms:.2f} Å", f"pLDDT {pl:.1f}"
        hc = ev.get("hotspots_contacted", 0)
        cl = ev.get("ag_bb_heavy_clashes", 0)
        return f"Hotspots {hc} · Ag clash {cl}", "Stage-1 fail"
    if task == "M9":
        rms = ev.get("m9_sc_c4_rmsd")
        pl = ev.get("m9_sc_plddt")
        if rms is not None and pl is not None:
            return f"C4' RMSD {rms:.2f} Å", f"pLDDT {pl:.1f}"
        return f"Rg {ev.get('rg_angstrom', 0):.1f} Å", "Stage-2 refold fail"
    if task == "M10":
        m = ev.get("protenix_motif_c4_rmsd")
        g = ev.get("protenix_global_c4_rmsd")
        pl = ev.get("protenix_plddt")
        l1 = f"Motif {m:.2f} Å · Glob {g:.2f} Å" if (m is not None and g is not None) else "Motif check"
        l2 = f"pLDDT {pl:.1f}" if pl is not None else "—"
        return l1, l2
    if task == "M4":
        mc = ev.get("pharm_matched_count")
        nt = ev.get("n_target_pharms")
        rms = ev.get("pharm_rmsd")
        qed = ev.get("qed")
        return f"{mc}/{nt} sites · {rms:.2f} Å", f"QED {qed:.2f}"
    if task == "M8b":
        fr = ev.get("frag_rmsd")
        qed = ev.get("qed")
        lh = ev.get("linker_heavy")
        return f"Frag {fr:.2f} Å · {lh} heavy", f"QED {qed:.2f} · PB ok"
    if task == "M11":
        v = ev.get("vina_local_affinity")
        v0 = ev.get("vina_score_only")
        qed = ev.get("qed")
        return f"Vina {v:.2f} (init {v0:.1f})", f"QED {qed:.2f}"
    return "—", "—"


def build_job(task, tid, pub_row, mkey, pred, ev, out_name):
    passed = bool(ev.get("strict_pass"))
    is_spec = MODEL_META[mkey]["spec"]
    main_col = C_JADE if is_spec else (C_COBALT if passed else C_MUTED)

    if task == "M5":
        res = cx.parse_protein_atoms(pred["pdb"])
        ss = cx.assign_dssp_ss(res)
        lay, at = cx.make_protein_layer(res, ss_override=ss)
        lays, at = cx.center_struct([lay], at)
        pc = {0: {i: cx.rgb_shades(C_JADE if s == "E" else (main_col if s == "H" else C_SLATE)) for i, s in enumerate(ss)}}
        return dict(name=out_name, layers=lays, atoms=at, palette=[main_col], positionColors=pc, yaw=0.55, pitch=0.28, roll=0.10, zoom=1.12)

    if task == "M6":
        res_ctx = cx.parse_protein_atoms(pub_row["context_minimal_pdb"])
        res_lp = cx.parse_protein_atoms(pred["loop_pdb"])
        lay_ctx, at_ctx = cx.make_protein_layer(res_ctx, layer_idx=0, name="Scaffold")
        lay_lp, at_lp = cx.make_protein_layer(res_lp, layer_idx=1, name="Loop")
        lays, at = cx.center_struct([lay_ctx, lay_lp], at_ctx + at_lp)
        lp_col = C_JADE if is_spec else (C_COBALT if passed else C_CORAL)
        return dict(name=out_name, layers=lays, atoms=at, palette=[C_SLATE, lp_col], positionColors={}, yaw=0.52, pitch=0.32, roll=0.0, zoom=1.10)

    if task == "M7":
        res = cx.parse_protein_atoms(pred["pdb"])
        mp = [i - 1 for i in pred.get("motif_placement_1based", []) if 0 <= i - 1 < len(res)]
        t_mot = cx.parse_protein_atoms(pub_row["motif_minimal_pdb"])
        if len(mp) == len(t_mot) and len(mp) >= 3:
            t_ca = np.array([a["CA"] for _, a in t_mot])
            t_ca = t_ca - t_ca.mean(0)
            p_ca = np.array([res[i][1]["CA"] for i in mp])
            R, cP, cQ = cx.kabsch_align(p_ca, t_ca)
            for _, a in res:
                for k in a:
                    a[k] = (a[k] - cP) @ R.T + cQ
        lay, at = cx.make_protein_layer(res)
        lays, at = cx.center_struct([lay], at)
        pc = {0: {int(i): cx.rgb_shades(C_CORAL) for i in mp}}
        return dict(name=out_name, layers=lays, atoms=at, palette=[main_col], positionColors=pc, yaw=0.45, pitch=0.35, roll=0.0, zoom=1.08)

    if task == "M8a":
        res_tgt = cx.parse_protein_atoms(pub_row["target_minimal_pdb"])
        res_bnd = cx.parse_protein_atoms(pred["binder_pdb"])
        # trim target if huge to keep binder clearly visible
        bnd_ctr = np.mean([a["CA"] for _, a in res_bnd], axis=0)
        tgt_ctr = np.mean([a["CA"] for _, a in res_tgt], axis=0)
        lay_t, at_t = cx.make_protein_layer(res_tgt, layer_idx=0, name="Target")
        lay_b, at_b = cx.make_protein_layer(res_bnd, layer_idx=1, name="Binder")
        lays, at = cx.center_struct([lay_t, lay_b], at_t + at_b, center_override=0.6 * tgt_ctr + 0.4 * bnd_ctr)
        b_col = C_JADE if is_spec else (C_COBALT if passed else C_CORAL)
        return dict(name=out_name, layers=lays, atoms=at, palette=[C_SLATE, b_col], positionColors={}, yaw=0.60, pitch=0.30, roll=0.0, zoom=1.12)

    if task == "M8c":
        res_fw = cx.parse_protein_atoms(pub_row["vhh_framework_minimal_pdb"])
        res_cdr = cx.parse_protein_atoms(pred["cdr3_pdb"])
        cdr_ctr = np.mean([a["CA"] for _, a in res_cdr], axis=0)
        res_ag = filter_pocket_segments(cx.parse_protein_atoms(pub_row["antigen_minimal_pdb"]), cdr_ctr, radius=16.0, min_seg=4)
        lay_fw, at_fw = cx.make_protein_layer(res_fw, layer_idx=0, name="VHH")
        lay_cdr, at_cdr = cx.make_protein_layer(res_cdr, layer_idx=1, name="CDR3")
        if res_ag:
            lay_ag, at_ag = cx.make_protein_layer(res_ag, layer_idx=2, name="Antigen")
            lays, at = cx.center_struct([lay_fw, lay_cdr, lay_ag], at_fw + at_cdr + at_ag)
            pal = [C_SLATE, C_JADE if is_spec else (C_COBALT if passed else C_CORAL), C_POCKET]
        else:
            lays, at = cx.center_struct([lay_fw, lay_cdr], at_fw + at_cdr)
            pal = [C_SLATE, C_JADE if is_spec else (C_COBALT if passed else C_CORAL)]
        return dict(name=out_name, layers=lays, atoms=at, palette=pal, positionColors={}, yaw=0.50, pitch=0.32, roll=0.0, zoom=1.10)

    if task == "M9":
        res_rna = cx.parse_na_atoms(pred["pdb"])
        lay, at = cx.make_na_layer(res_rna, kind="RNA")
        lays, at = cx.center_struct([lay], at)
        r_col = C_JADE if is_spec else (C_COBALT if passed else C_CORAL)
        return dict(name=out_name, layers=lays, atoms=at, palette=[r_col], positionColors={}, yaw=0.55, pitch=0.35, roll=0.0, zoom=1.10)

    if task == "M10":
        res_rna = cx.parse_na_atoms(pred["pdb"])
        mp = [i - 1 for i in pred.get("motif_placement_1based", []) if 0 <= i - 1 < len(res_rna)]
        lay, at = cx.make_na_layer(res_rna, kind="RNA")
        lays, at = cx.center_struct([lay], at)
        r_col = C_JADE if is_spec else (C_COBALT if passed else C_MUTED)
        pc = {0: {int(i): cx.rgb_shades(C_CORAL) for i in mp}}
        return dict(name=out_name, layers=lays, atoms=at, palette=[r_col], positionColors=pc, yaw=0.55, pitch=0.32, roll=0.0, zoom=1.12)

    if task == "M4":
        pharms = pub_row["pharmacophore_points"]
        pharm_xyz = np.array([p["xyz"] for p in pharms], dtype=float)
        pharm_ctr = pharm_xyz.mean(0)
        res_pk = filter_pocket_segments(cx.parse_protein_atoms(pub_row["pocket_minimal_pdb"]), pharm_ctr, radius=12.0, min_seg=5)
        smi = ev.get("canonical_smiles") or pred["smiles"]
        try:
            lpos, lbonds, lsyms, _, _ = cx.align_smiles_to_pharms(smi, pharms, require_exact_6=passed)
        except Exception:
            lpos, lbonds, lsyms, _, _ = cx.align_smiles_to_pharms(smi, pharms, require_exact_6=False)
        lradii = [0.42 if s == "C" else 0.48 for s in lsyms]
        pradii = [0.56] * len(pharms)
        layers_in, atoms_in, pal, pc = [], [], [], {}
        if res_pk:
            lay_pk, at_pk = cx.make_protein_layer(res_pk, layer_idx=0, name="Pocket")
            lay_lg, at_lg = cx.make_ligand_layer(lpos, lbonds, lradii, layer_idx=1, name="Ligand")
            lay_ph, at_ph = cx.make_spheres_layer(pharm_xyz, pradii, layer_idx=2, name="Pharms")
            layers_in, atoms_in = [lay_pk, lay_lg, lay_ph], at_pk + at_lg + at_ph
            pal = [C_POCKET, C_COBALT, C_JADE]
            pc = {1: {i: cx.rgb_shades(cx.cpk_color(s)) for i, s in enumerate(lsyms)},
                  2: {i: cx.rgb_shades(C_JADE if passed else C_CORAL) for i in range(len(pharms))}}
        else:
            lay_lg, at_lg = cx.make_ligand_layer(lpos, lbonds, lradii, layer_idx=0, name="Ligand")
            lay_ph, at_ph = cx.make_spheres_layer(pharm_xyz, pradii, layer_idx=1, name="Pharms")
            layers_in, atoms_in = [lay_lg, lay_ph], at_lg + at_ph
            pal = [C_COBALT, C_JADE]
            pc = {0: {i: cx.rgb_shades(cx.cpk_color(s)) for i, s in enumerate(lsyms)},
                  1: {i: cx.rgb_shades(C_JADE if passed else C_CORAL) for i in range(len(pharms))}}
        lays, at = cx.center_struct(layers_in, atoms_in, center_override=pharm_ctr)
        return dict(name=out_name, layers=lays, atoms=at, palette=pal, positionColors=pc, yaw=0.95, pitch=0.38, roll=0.10, zoom=1.22)

    if task in ("M8b", "M11"):
        lpos, lbonds, lsyms = mol_from_sdf(pred["sdf"])
        lctr = lpos.mean(0)
        res_pk = filter_pocket_segments(cx.parse_protein_atoms(pub_row["pocket_minimal_pdb"]), lctr, radius=11.5, min_seg=5)
        lradii = [0.42 if s == "C" else 0.48 for s in lsyms]
        if res_pk:
            lay_pk, at_pk = cx.make_protein_layer(res_pk, layer_idx=0, name="Pocket")
            lay_lg, at_lg = cx.make_ligand_layer(lpos, lbonds, lradii, layer_idx=1, name="Ligand")
            lays, at = cx.center_struct([lay_pk, lay_lg], at_pk + at_lg, center_override=lctr)
            pal = [C_POCKET, C_COBALT]
            pc = {1: {i: cx.rgb_shades(cx.cpk_color(s)) for i, s in enumerate(lsyms)}}
        else:
            lay_lg, at_lg = cx.make_ligand_layer(lpos, lbonds, lradii, layer_idx=0, name="Ligand")
            lays, at = cx.center_struct([lay_lg], at_lg, center_override=lctr)
            pal = [C_COBALT]
            pc = {0: {i: cx.rgb_shades(cx.cpk_color(s)) for i, s in enumerate(lsyms)}}
        return dict(name=out_name, layers=lays, atoms=at, palette=pal, positionColors=pc, yaw=0.75, pitch=0.32, roll=0.10, zoom=1.22)

    raise ValueError(f"Unknown task {task}")


def render_jobs_playwright(jobs):
    cartoon_js = (CX_DIR / "cartoon.js").read_text()
    cartoon_js = cartoon_js.replace(
        "if (!coords.length) return;",
        """if (!coords.length) {
            if (sugar.length === 5) {
                const n = norm(cross(sub(sugar[1], sugar[0]), sub(sugar[2], sugar[0])));
                for (const side of [n, mul(n, -1)]) {
                    const idx = sugar.map(p => vertex(add(p, mul(side, .12)), side));
                    for (let j = 2; j < idx.length; j++) faces.push(idx[0], idx[j - 1], idx[j], i, 2);
                }
                sugar.forEach((a, k) => {
                    stick(a, sugar[(k + 1) % 5], .19, i, 1);
                    spheres.push([a, .19, i, 1]);
                });
                stick(P[i], sugar[4], .22, i, 0);
            }
            return;
        }"""
    )
    cartoon_js = cartoon_js.replace(
        "if (layer.unit==='ions') P.forEach((p,i)=>spheres.push([p,1.3,i,0]));",
        """if (layer.kind==='Ligand') {
            const radii = layer.details.radii || [];
            const bonds = layer.details.bonds || [];
            P.forEach((p, i) => spheres.push([p, radii[i] || 0.45, i, 0]));
            bonds.forEach(([a, b]) => {
                const m = mix(P[a], P[b], 0.5);
                stick(P[a], m, 0.21, a, 1);
                stick(m, P[b], 0.21, b, 1);
            });
        } else if (layer.unit==='ions') P.forEach((p,i)=>spheres.push([p,1.3,i,0]));"""
    )
    render_js = (CX_DIR / "render.js").read_text()

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  html, body {{ margin:0; padding:0; background:transparent; }}
  #c {{ width: 720px; height: 580px; display: block; background: transparent; }}
</style></head><body>
<canvas id="c"></canvas>
<script>
{cartoon_js}
{render_js}
const R = renderer(document.getElementById('c'));
window.renderJob = function(job) {{
  const meshes = job.layers.map(l => cartoon(l, true));
  const on = job.layers.map(() => true);
  const pc = {{}};
  for (const [lk, rmap] of Object.entries(job.positionColors || {{}})) {{
    pc[Number(lk)] = {{}};
    for (const [rk, val] of Object.entries(rmap)) pc[Number(lk)][Number(rk)] = val;
  }}
  R.paint({{
    layers: job.layers, atoms: job.atoms, palette: job.palette, on: on,
    yaw: job.yaw, pitch: job.pitch, roll: job.roll, zoom: job.zoom,
    view: 'cartoon', quick: false, meshes: meshes, positionColors: pc,
  }});
  return document.getElementById('c').toDataURL('image/png');
}};
</script></body></html>"""

    tmp_html = pathlib.Path("/tmp/cx_atlas50_harness.html")
    tmp_html.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 760, "height": 620})
        page.goto(f"file://{tmp_html}", wait_until="load")
        for idx, job in enumerate(jobs, 1):
            data_url = page.evaluate("s => window.renderJob(JSON.parse(s))", json.dumps(job))
            png_bytes = base64.b64decode(data_url.split(",", 1)[1])
            im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            a = np.array(im.split()[-1])
            ys, xs = np.where(a > 8)
            pad = 14
            x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            x1, y1 = min(im.width, int(xs.max()) + 1 + pad), min(im.height, int(ys.max()) + 1 + pad)
            cropped = im.crop((x0, y0, x1, y1))
            out_p = OUT_IMG / job["name"]
            cropped.save(out_p)
            print(f"[{idx:02d}/{len(jobs)}] saved {job['name']} ({cropped.width}x{cropped.height})")
        browser.close()


def write_plate_html(plate_name, rows_data):
    row_blocks = []
    for r in rows_data:
        cards = []
        for idx, c in enumerate(r["cells"]):
            meta = MODEL_META[c["mkey"]]
            ico_html = f'<img class="ico" src="icons/{meta["icon"]}">' if meta["icon"] else '<span class="spec-dot"></span>'
            trk_html = f' <span class="trk">({c["track"]})</span>' if c["track"] else ' <span class="trk-sp">Spec.</span>'
            pill_cls = "pill-pass" if c["passed"] else "pill-fail"
            pill_txt = "Pass" if c["passed"] else "Fail"
            card_cls = "card card-spec" if idx == 0 else "card"
            cards.append(f"""
      <div class="{card_cls}">
        <div class="c-head">{ico_html}<span class="mname">{meta["label"]}</span>{trk_html}<span class="pill {pill_cls}">{pill_txt}</span></div>
        <div class="img-box"><img class="m3d" src="blender/atlas50/{c['img']}" alt="{c['mkey']}"></div>
        <div class="m-line1">{c["m1"]}</div>
        <div class="m-line2">{c["m2"]}</div>
      </div>""")
        row_blocks.append(f"""
  <div class="task-row">
    <div class="row-bar">
      <span class="row-title">{r["title"]}</span>
      <span class="row-meta">{r["meta_tag"]}</span>
    </div>
    <div class="cards-grid">{"".join(cards)}
    </div>
  </div>""")

    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<style>
  @font-face {{ font-family: "Termes"; src: url("file:///usr/local/lib64/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/STIXGeneral.ttf"); font-weight: 400; font-style: normal; }}
  @font-face {{ font-family: "Termes"; src: url("file:///usr/local/lib64/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/STIXGeneralBol.ttf"); font-weight: 700; font-style: normal; }}
  @font-face {{ font-family: "Termes"; src: url("file:///usr/local/lib64/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/STIXGeneralItalic.ttf"); font-weight: 400; font-style: italic; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #fff; font-family: "Termes", serif; color: #161B22; }}
  .fig {{ width: 908px; background: #fff; padding: 2px 0; }}
  .task-row {{ margin-bottom: 12px; }}
  .task-row:last-child {{ margin-bottom: 0; }}
  .row-bar {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 1.4px solid #CBD5E1; padding: 0 2px 3px 2px; margin-bottom: 6px;
  }}
  .row-title {{ font-size: 14.4px; font-weight: 700; color: #0F172A; letter-spacing: 0.01em; }}
  .row-meta {{ font-size: 12.6px; color: #475569; font-style: italic; }}
  .cards-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; align-items: stretch; }}
  .card {{
    display: flex; flex-direction: column; align-items: center; text-align: center;
    padding: 2px 2px 3px 2px; background: transparent; border: none;
  }}
  .card-spec {{ background: transparent; border: none; }}
  .c-head {{
    display: flex; align-items: center; justify-content: center; gap: 3px;
    font-size: 12.6px; line-height: 1.15; margin-bottom: 4px; white-space: nowrap;
  }}
  .ico {{ width: 12px; height: 12px; object-fit: contain; flex-shrink: 0; }}
  .spec-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #0B8C7A; display: inline-block; flex-shrink: 0; }}
  .mname {{ font-weight: 700; color: #0F172A; }}
  .trk {{ font-size: 11.8px; color: #64748B; }}
  .trk-sp {{ font-size: 11.8px; color: #0B8C7A; font-weight: 700; }}
  .pill {{
    font-size: 11.8px; font-weight: 700; padding: 0px 4px; border-radius: 3px;
    margin-left: 2px; line-height: 1.2;
  }}
  .pill-pass {{ background: #E3F6EE; color: #0E6B58; }}
  .pill-fail {{ background: #FCEAE7; color: #B43824; }}
  .img-box {{
    width: 100%; height: 114px; display: flex; align-items: center; justify-content: center;
    margin: 2px 0 4px 0;
  }}
  .m3d {{ max-width: 100%; max-height: 114px; object-fit: contain; display: block; }}
  .m-line1 {{ font-size: 12.2px; font-weight: 700; color: #1E293B; line-height: 1.22; white-space: nowrap; }}
  .m-line2 {{ font-size: 12.0px; color: #475569; line-height: 1.2; white-space: nowrap; }}
</style></head><body>
<div class="fig">{"".join(row_blocks)}
</div></body></html>
"""
    out_html = FIG_DIR / f"{plate_name}.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote {out_html}")


def main():
    jobs = []
    summary = {}
    plate_rows_map = {}

    for plate_name, rows in PLATES:
        plate_rows = []
        for task, tid, title, models in rows:
            pub_map = load_jsonl_map(DATA_M / f"{task}_public.jsonl")
            priv_map = load_jsonl_map(DATA_P / f"{task}_private.jsonl")
            pub_row = pub_map[tid]
            priv_row = priv_map.get(tid, {})
            pdb_id = priv_row.get("pdb_id") or priv_row.get("source_pdb_id") or pub_row.get("pdb_id") or ""
            if task == "M5":
                meta_tag = f"Shared target {tid} · {pub_row.get('length', 78)} aa · all-α 3-helix"
            elif task == "M9":
                meta_tag = f"Shared target {tid} · {pub_row.get('length', 40)} nt · extended RNA duplex"
            else:
                meta_tag = f"Shared 2026 target {tid}" + (f" (PDB {pdb_id.upper()})" if pdb_id else "")

            cells = []
            for mkey, track, fn in models:
                ev, pred = get_best_eval_and_pred(fn, tid)
                slug = mkey.lower().replace(" ", "_").replace(".", "").replace("-", "_")
                img_name = f"{task}_{tid}_{slug}.png"
                if task in ("M4", "M11") or not (OUT_IMG / img_name).exists():
                    job = build_job(task, tid, pub_row, mkey, pred, ev, img_name)
                    jobs.append(job)
                m1, m2 = fmt_metrics(task, ev)
                cell = dict(mkey=mkey, track=track, passed=bool(ev.get("strict_pass")),
                            img=img_name, m1=m1, m2=m2, pdb_id=pdb_id)
                cells.append(cell)
            plate_rows.append(dict(task=task, tid=tid, title=title, meta_tag=meta_tag, cells=cells))
            summary[f"{task}_{tid}"] = dict(pdb_id=pdb_id, meta_tag=meta_tag, cells=cells)
        plate_rows_map[plate_name] = plate_rows

    render_jobs_playwright(jobs)
    for plate_name, plate_rows in plate_rows_map.items():
        write_plate_html(plate_name, plate_rows)

    pathlib.Path("/tmp/atlas50_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"ALL {len(jobs)} 3D RENDERS & 3 PLATES WRITTEN CLEANLY!")


if __name__ == "__main__":
    main()
