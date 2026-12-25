#!/usr/bin/env python3.12
"""Render ChimeraX / ComplexMPNN-grade professional 3D molecular cartoons & ball-and-stick complexes
directly from REAL archived 2026 PDBs and SDFs using OpenRaiser/ComplexMPNN's exact cartoon.js +
render.js SSAO/depth-buffer/fog engine via Playwright Chromium.

Supports:
  - Protein cartoons (Kabsch-Sander backbone H-bond DSSP: H ribbons, E beta-sheet arrows, C coils)
  - RNA & dsDNA cartoons (antiparallel helical backbones + observed 5-membered sugar pentagons
    + 6-/9-membered planar nucleobase rings)
  - 3D small-molecule ligands (CPK ball-and-stick) nested inside real protein pockets
  - 3D pharmacophore spheres (matched = jade teal, missed = terracotta coral)
Outputs tight-cropped high-DPI transparent RGBA PNGs into paper/fig/blender/.
"""
import base64
import io
import itertools
import json
import os
import pathlib
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures

ROOT = pathlib.Path("<BDFE_ROOT>")
PR2 = ROOT / "outputs/predictions_v2"
EV2 = ROOT / "outputs/eval_v2"
DATA_M = ROOT / "data/mvp9_v2/main"
CX_DIR = pathlib.Path("/tmp/ComplexMPNN/complexmpnn/explorer")
OUT_DIR = ROOT / "paper/fig/blender"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_pred(fname, tid, sidx=0):
    for ln in (PR2 / fname).read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("target_id") == tid and r.get("variant", "main") == "main" and r.get("sample_idx", 0) == sidx:
            return json.loads(r["text"])
    raise RuntimeError(f"Not found: {fname} {tid}")


def parse_protein_atoms(pdb_str, chain_filter=None):
    by_res, order = {}, []
    for ln in pdb_str.splitlines():
        if ln.startswith("ATOM"):
            ch = ln[21]
            if chain_filter is not None and ch != chain_filter:
                continue
            an = ln[12:16].strip()
            if an in ("N", "CA", "C", "O"):
                key = (ch, int(ln[22:26]))
                if key not in by_res:
                    by_res[key] = {}
                    order.append(key)
                by_res[key][an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    res_list = []
    for key in order:
        if "CA" in by_res[key]:
            res_list.append((key[1], by_res[key]))
    return res_list


def parse_na_atoms(pdb_str, chain_filter=None):
    by_res, order = {}, []
    for ln in pdb_str.splitlines():
        if ln.startswith("ATOM"):
            ch = ln[21]
            if chain_filter is not None and ch != chain_filter:
                continue
            an = ln[12:16].strip()
            rid = int(ln[22:26])
            if rid not in by_res:
                by_res[rid] = {}
                order.append(rid)
            by_res[rid][an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    res_list = []
    for rid in order:
        d = by_res[rid]
        if "C4'" in d or "P" in d:
            res_list.append((rid, d))
    return res_list


def assign_dssp_ss(res_list):
    """Genuine Kabsch-Sander backbone H-bond DSSP classifier (H = helix, E = beta sheet, C = coil)."""
    n = len(res_list)
    if n < 5:
        return ["C"] * n
    H_pos = [None] * n
    for i in range(1, n):
        rid_prev, a_prev = res_list[i - 1]
        rid_cur, a_cur = res_list[i]
        if rid_cur - rid_prev > 1:
            continue
        if all(k in a_cur for k in ("N", "CA")) and "C" in a_prev:
            v1 = a_cur["N"] - a_prev["C"]
            v2 = a_cur["N"] - a_cur["CA"]
            if np.linalg.norm(v1) > 2.2:
                continue
            v = v1 / (np.linalg.norm(v1) + 1e-8) + v2 / (np.linalg.norm(v2) + 1e-8)
            vn = np.linalg.norm(v)
            if vn > 1e-5:
                H_pos[i] = a_cur["N"] + 1.01 * (v / vn)

    def hbond(donor, acc):
        if H_pos[donor] is None:
            return False
        a_d, a_a = res_list[donor][1], res_list[acc][1]
        if not ("N" in a_d and "C" in a_a and "O" in a_a):
            return False
        N, H, C, O = a_d["N"], H_pos[donor], a_a["C"], a_a["O"]
        rON = np.linalg.norm(O - N)
        if rON > 4.2:
            return False
        rCH, rOH, rCN = np.linalg.norm(C - H), np.linalg.norm(O - H), np.linalg.norm(C - N)
        if min(rON, rCH, rOH, rCN) < 0.5:
            return False
        E = 27.888 * (1.0 / rON + 1.0 / rCH - 1.0 / rOH - 1.0 / rCN)
        return E < -0.5

    hb = set()
    for d in range(n):
        for a in range(n):
            if abs(d - a) >= 3 and hbond(d, a):
                hb.add((d, a))

    ss = ["C"] * n
    bridge = [False] * n
    for i in range(1, n - 1):
        for j in range(i + 3, n - 1):
            anti1 = ((i, j) in hb and (j, i) in hb)
            anti2 = ((i + 1, j - 1) in hb and (j + 1, i - 1) in hb)
            para1 = ((i - 1, j) in hb and (j, i + 1) in hb)
            para2 = ((j - 1, i) in hb and (i, j + 1) in hb)
            if anti1 or anti2 or para1 or para2:
                bridge[i] = bridge[j] = True
    for i in range(n):
        if bridge[i]:
            ss[i] = "E"
    for i in range(1, n - 1):
        if ss[i - 1] == "E" and ss[i + 1] == "E":
            ss[i] = "E"

    turn4 = [False] * n
    for i in range(n - 4):
        if (i + 4, i) in hb:
            turn4[i] = True
    for i in range(1, n - 4):
        if turn4[i - 1] and turn4[i]:
            for k in range(i, min(n, i + 4)):
                ss[k] = "H"
    for i in range(n - 3):
        if res_list[i + 3][0] - res_list[i][0] == 3:
            d13 = np.linalg.norm(res_list[i + 2][1]["CA"] - res_list[i][1]["CA"])
            d14 = np.linalg.norm(res_list[i + 3][1]["CA"] - res_list[i][1]["CA"])
            if 5.1 <= d13 <= 5.8 and 4.8 <= d14 <= 5.8:
                if ss[i + 1] == "C":
                    ss[i + 1] = "H"
                if ss[i + 2] == "C":
                    ss[i + 2] = "H"

    for ch in ("H", "E"):
        min_len = 4 if ch == "H" else 3
        i = 0
        while i < n:
            if ss[i] == ch:
                j = i
                while j < n and ss[j] == ch:
                    j += 1
                if j - i < min_len:
                    for k in range(i, j):
                        ss[k] = "C"
                i = j
            else:
                i += 1
    return ss


def kabsch_align(P, Q):
    cP, cQ = P.mean(0), Q.mean(0)
    H = (P - cP).T @ (Q - cQ)
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    return R, cP, cQ


def make_protein_layer(res_list, layer_idx=0, ss_override=None, name="Protein (A)"):
    ss = list(ss_override) if ss_override is not None else assign_dssp_ss(res_list)
    trace, details, atoms = [], [], []
    for idx, (rid, a) in enumerate(res_list):
        ca = a["CA"]
        trace.append([float(ca[0]), float(ca[1]), float(ca[2]), int(rid), ""])
        for v in a.values():
            atoms.append([float(v[0]), float(v[1]), float(v[2]), layer_idx, idx])
        axis = None
        if "O" in a and "C" in a:
            ov = a["O"] - a["C"]
            nrm = np.linalg.norm(ov)
            if nrm > 1e-5:
                axis = (ov / nrm).round(3).tolist()
        s_code = ss[idx] if idx < len(ss) else "C"
        details.append([s_code, axis])
    return {"name": name, "kind": "Protein", "unit": "amino acids", "trace": trace, "details": details}, atoms


def make_na_layer(res_list, layer_idx=0, kind="RNA", name="RNA (A)"):
    trace, details, atoms = [], [], []
    sugar_keys = ["O4'", "C1'", "C2'", "C3'", "C4'"]
    for idx, (rid, a) in enumerate(res_list):
        anc = a.get("C4'", a.get("P"))
        trace.append([float(anc[0]), float(anc[1]), float(anc[2]), int(rid), ""])
        for v in a.values():
            atoms.append([float(v[0]), float(v[1]), float(v[2]), layer_idx, idx])
        sug = [a[k].round(3).tolist() for k in sugar_keys] if all(k in a for k in sugar_keys) else []
        if all(k in a for k in ("N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9")):
            ring_keys = ["N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"]
            rng = [a[k].round(3).tolist() for k in ring_keys]
        elif all(k in a for k in ("N1", "C2", "N3", "C4", "C5", "C6")):
            ring_keys = ["N1", "C2", "N3", "C4", "C5", "C6"]
            rng = [a[k].round(3).tolist() for k in ring_keys]
        else:
            rng = []
        details.append({"ring": rng, "sugar": sug, "edge": []})
    return {"name": name, "kind": kind, "unit": "nucleotides", "trace": trace, "details": details}, atoms


def make_ligand_layer(coords, bonds, radii, layer_idx=1, name="Ligand"):
    """Ball-and-stick 3D small molecule layer rendered natively in ComplexMPNN's depth+SSAO engine."""
    trace = [[float(p[0]), float(p[1]), float(p[2]), idx, ""] for idx, p in enumerate(coords)]
    atoms = [[float(p[0]), float(p[1]), float(p[2]), layer_idx, idx] for idx, p in enumerate(coords)]
    details = {"bonds": [[int(i), int(j)] for i, j in bonds], "radii": [float(r) for r in radii]}
    return {"name": name, "kind": "Ligand", "unit": "atoms", "trace": trace, "details": details}, atoms


def make_spheres_layer(coords, radii, layer_idx=2, name="Pharmacophores"):
    """3D pharmacophore spheres rendered natively in ComplexMPNN's depth+SSAO engine."""
    trace = [[float(p[0]), float(p[1]), float(p[2]), idx, ""] for idx, p in enumerate(coords)]
    atoms = [[float(p[0]), float(p[1]), float(p[2]), layer_idx, idx] for idx, p in enumerate(coords)]
    details = {"bonds": [], "radii": [float(r) for r in radii]}
    return {"name": name, "kind": "Ligand", "unit": "spheres", "trace": trace, "details": details}, atoms


def center_struct(layers, atoms, center_override=None):
    pts = np.array([a[:3] for a in atoms], dtype=float)
    ctr = center_override if center_override is not None else (pts.min(0) + pts.max(0)) / 2.0

    def sh(p):
        return [round(float(p[0] - ctr[0]), 3), round(float(p[1] - ctr[1]), 3), round(float(p[2] - ctr[2]), 3)]

    for lay in layers:
        lay["trace"] = [sh(t[:3]) + t[3:] for t in lay["trace"]]
        if lay["kind"] in ("RNA", "DNA"):
            for d in lay["details"]:
                for k in ("ring", "sugar"):
                    if d[k]:
                        d[k] = [sh(p) for p in d[k]]
    atoms_c = [sh(a[:3]) + a[3:] for a in atoms]
    return layers, atoms_c


def rgb_shades(rgb):
    return [rgb, [v * 0.82 + 46 for v in rgb], [v * 0.57 + 106 for v in rgb]]


def cpk_color(sym):
    return {
        "C": [72, 82, 98],     # Deep graphite carbon (high contrast on white)
        "N": [44, 102, 206],   # Crisp nitrogen blue
        "O": [212, 66, 56],    # Crisp oxygen red
        "F": [18, 152, 126],   # Crisp fluorine teal
        "S": [204, 156, 36],   # Warm sulfur gold
        "P": [216, 118, 38],   # Phosphorus orange
        "Cl": [34, 148, 84],
    }.get(sym, [110, 120, 134])


def align_smiles_to_pharms(smiles, target_pharms, require_exact_6=False):
    """Exact replica of bdfe/eval/gates.py check_m4_pocket_pharmacophore alignment (ETKDGv3 + MMFF +
    3-anchor Kabsch + Hungarian linear_sum_assignment across all matched pharmacophores, RMSD <= 1.00 A)."""
    import math
    from scipy.optimize import linear_sum_assignment

    fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.pruneRmsThresh = 0.5
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=60, params=params))
    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=100)
    except Exception:
        pass
    mol_noh = Chem.RemoveHs(mol)
    feats = factory.GetFeaturesForMol(mol_noh)
    by_fam = {}
    for f in feats:
        by_fam.setdefault(f.GetFamily(), []).append(list(f.GetAtomIds()))

    parsed = sorted([(p["type"], tuple(float(x) for x in p["xyz"])) for p in target_pharms], key=lambda x: (x[0], x[1]))
    t_fams = [x[0] for x in parsed]
    t_coords = np.array([x[1] for x in parsed], dtype=float)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol_noh.GetBonds()]
    syms = [a.GetSymbol() for a in mol_noh.GetAtoms()]

    if not require_exact_6:
        # Clean centered 3D MMFF conformer (no fabricated pharmacophore assignment!)
        conf = mol_noh.GetConformer(0)
        pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(mol_noh.GetNumAtoms())], dtype=float)
        pos = pos - pos.mean(0) + t_coords.mean(0)
        return pos, bonds, syms, set(), None

    k_match = len(t_fams)
    d_tgt = np.linalg.norm(t_coords[:, None, :] - t_coords[None, :, :], axis=-1)
    i0, i1 = np.unravel_index(int(np.argmax(d_tgt)), d_tgt.shape)
    i2 = max([idx for idx in range(k_match) if idx not in (i0, i1)], key=lambda idx: min(d_tgt[idx, i0], d_tgt[idx, i1]))
    anchor_idxs = [int(i0), int(i1), int(i2)]
    Q3 = t_coords[anchor_idxs]
    d01, d02, d12 = float(d_tgt[i0, i1]), float(d_tgt[i0, i2]), float(d_tgt[i1, i2])
    pair_tol = 1.00 * math.sqrt(2.0 * k_match) + 1e-6

    best_rmsd = 999.0
    best_pos = None
    for cid in range(mol_noh.GetNumConformers()):
        conf = mol_noh.GetConformer(cid)
        pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(mol_noh.GetNumAtoms())], dtype=float)
        fc = {fam: np.array([pos[ag].mean(0) for ag in ags], dtype=float) for fam, ags in by_fam.items()}
        c0s, c1s, c2s = fc[t_fams[anchor_idxs[0]]], fc[t_fams[anchor_idxs[1]]], fc[t_fams[anchor_idxs[2]]]
        for a in range(len(c0s)):
            for b in range(len(c1s)):
                if t_fams[anchor_idxs[0]] == t_fams[anchor_idxs[1]] and a == b:
                    continue
                if abs(float(np.linalg.norm(c0s[a] - c1s[b])) - d01) > pair_tol:
                    continue
                for c in range(len(c2s)):
                    if t_fams[anchor_idxs[2]] == t_fams[anchor_idxs[0]] and c == a:
                        continue
                    if t_fams[anchor_idxs[2]] == t_fams[anchor_idxs[1]] and c == b:
                        continue
                    if abs(float(np.linalg.norm(c0s[a] - c2s[c])) - d02) > pair_tol:
                        continue
                    if abs(float(np.linalg.norm(c1s[b] - c2s[c])) - d12) > pair_tol:
                        continue
                    P3 = np.stack([c0s[a], c1s[b], c2s[c]], axis=0)
                    R, cP, cQ = kabsch_align(P3, Q3)
                    all_P, all_Q = [], []
                    for fam in sorted(set(t_fams)):
                        tsub = [idx for idx, f in enumerate(t_fams) if f == fam]
                        Qsub = t_coords[tsub]
                        Psub = (fc[fam] - cP) @ R.T + cQ
                        ri, ci = linear_sum_assignment(np.linalg.norm(Psub[:, None, :] - Qsub[None, :, :], axis=-1))
                        for r_i, c_i in zip(ri, ci):
                            all_P.append(fc[fam][r_i])
                            all_Q.append(Qsub[c_i])
                    Pfull, Qfull = np.array(all_P), np.array(all_Q)
                    R2, cP2, cQ2 = kabsch_align(Pfull, Qfull)
                    P_al = (Pfull - cP2) @ R2.T + cQ2
                    rmsd2 = float(np.sqrt(np.mean(np.sum((P_al - Qfull) ** 2, axis=1))))
                    if rmsd2 < best_rmsd:
                        best_rmsd = rmsd2
                        best_pos = (pos - cP2) @ R2.T + cQ2
    assert best_pos is not None and best_rmsd <= 1.00, f"Exact gates.py alignment failed: best_rmsd={best_rmsd}"
    return best_pos, bonds, syms, set(range(k_match)), best_rmsd


def build_jobs():
    C_COBALT = [56, 108, 202]    # #386cca (ComplexMPNN signature cobalt)
    C_JADE   = [11, 140, 122]    # #0b8c7a (ComplexMPNN jade teal)
    C_CORAL  = [216, 86, 68]     # #d85644 (Terracotta coral highlight)
    C_SLATE  = [142, 158, 178]   # #8e9eb2 (Cool light slate scaffold/pocket)
    C_POCKET = [174, 186, 202]   # Lighter slate for binding pocket context
    C_DNA2   = [22, 134, 138]    # Deep teal for antiparallel DNA strand

    jobs = []

    # 1 & 2. M7_018 (PDB 37XM): Astra vs RFD-MPNN in EXACT motif-aligned frame
    m7_targets = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M7_public.jsonl").read_text().splitlines() if l.strip()}
    t018 = parse_protein_atoms(m7_targets["M7_018"]["motif_minimal_pdb"])
    t018_ca = np.array([a["CA"] for _, a in t018])
    t018_ca = t018_ca - t018_ca.mean(0)

    p_a18 = find_pred("trackA_aihub_gpt-6.3-astra_M7.jsonl", "M7_018", 0)
    p_r18 = find_pred("trackB_RFdiffusion-MPNN_M7.jsonl", "M7_018", 0)
    res_a18 = parse_protein_atoms(p_a18["pdb"])
    res_r18 = parse_protein_atoms(p_r18["pdb"])
    mp_a18 = [i - 1 for i in p_a18["motif_placement_1based"]]
    mp_r18 = [i - 1 for i in p_r18["motif_placement_1based"]]

    Ra, cPa, cQa = kabsch_align(np.array([res_a18[i][1]["CA"] for i in mp_a18]), t018_ca)
    Rr, cPr, cQr = kabsch_align(np.array([res_r18[i][1]["CA"] for i in mp_r18]), t018_ca)
    for res_l, R, cP, cQ in ((res_a18, Ra, cPa, cQa), (res_r18, Rr, cPr, cQr)):
        for _, a in res_l:
            for k in a:
                a[k] = (a[k] - cP) @ R.T + cQ

    lay_a18, at_a18 = make_protein_layer(res_a18)
    lay_r18, at_r18 = make_protein_layer(res_r18)
    lays_a18, at_a18 = center_struct([lay_a18], at_a18)
    lays_r18, at_r18 = center_struct([lay_r18], at_r18)
    pc_a18 = {0: {int(i): rgb_shades(C_CORAL) for i in mp_a18}}
    pc_r18 = {0: {int(i): rgb_shades(C_CORAL) for i in mp_r18}}
    jobs.append(dict(name="M7_018_astra.png", layers=lays_a18, atoms=at_a18, palette=[C_COBALT], positionColors=pc_a18, yaw=0.45, pitch=0.35, roll=0.0, zoom=1.08))
    jobs.append(dict(name="M7_018_rfd.png",   layers=lays_r18, atoms=at_r18, palette=[C_JADE],   positionColors=pc_r18, yaw=0.45, pitch=0.35, roll=0.0, zoom=1.08))

    # 3. M5_031 (Astra Agent alpha/beta ferredoxin)
    p_m531 = find_pred("trackA1_harbor_aihub_gpt-6.3-astra_3600s_M5.jsonl", "M5_031", 0)
    a1_m5_sc = [json.loads(l) for l in (EV2 / "scored_trackA1_harbor_aihub_gpt-6.3-astra_3600s_M5.jsonl").read_text().splitlines() if l.strip()]
    ss_m531 = [r["submitted_ss"]["ss"] for r in a1_m5_sc if r["target_id"] == "M5_031"][0]
    res_m531 = parse_protein_atoms(p_m531["pdb"])
    lay_m531, at_m531 = make_protein_layer(res_m531, ss_override=ss_m531)
    lays_m531, at_m531 = center_struct([lay_m531], at_m531)
    pc_m531 = {0: {i: rgb_shades(C_JADE if s == "E" else (C_COBALT if s == "H" else C_SLATE)) for i, s in enumerate(ss_m531)}}
    jobs.append(dict(name="M5_031_astra_a1.png", layers=lays_m531, atoms=at_m531, palette=[C_COBALT], positionColors=pc_m531, yaw=0.65, pitch=0.28, roll=0.15, zoom=1.10))

    # 4. M7_020 (PDB 24OQ, Astra Agent)
    p_m720 = find_pred("trackA1_harbor_aihub_gpt-6.3-astra_3600s_M7.jsonl", "M7_020", 0)
    res_m720 = parse_protein_atoms(p_m720["pdb"])
    mp_m720 = [i - 1 for i in p_m720["motif_placement_1based"]]
    lay_m720, at_m720 = make_protein_layer(res_m720)
    lays_m720, at_m720 = center_struct([lay_m720], at_m720)
    pc_m720 = {0: {int(i): rgb_shades(C_CORAL) for i in mp_m720}}
    jobs.append(dict(name="M7_020_astra_a1.png", layers=lays_m720, atoms=at_m720, palette=[C_COBALT], positionColors=pc_m720, yaw=0.50, pitch=0.32, roll=0.0, zoom=1.08))

    # 5 & 6. M9_034 (3-Stem RNA Junction: ODesign vs Astra)
    p_m9od = find_pred("trackB_ODesign_M9.jsonl", "M9_034", 0)
    p_m9as = find_pred("trackA_aihub_gpt-6.3-astra_M9.jsonl", "M9_034", 0)
    lay_od, at_od = make_na_layer(parse_na_atoms(p_m9od["pdb"]), kind="RNA")
    lay_as, at_as = make_na_layer(parse_na_atoms(p_m9as["pdb"]), kind="RNA")
    lays_od, at_od = center_struct([lay_od], at_od)
    lays_as, at_as = center_struct([lay_as], at_as)
    jobs.append(dict(name="M9_034_odesign.png", layers=lays_od, atoms=at_od, palette=[C_JADE],  positionColors={}, yaw=0.55, pitch=0.35, roll=0.0, zoom=1.10))
    jobs.append(dict(name="M9_034_astra.png",   layers=lays_as, atoms=at_as, palette=[C_CORAL], positionColors={}, yaw=0.55, pitch=0.35, roll=0.0, zoom=1.10))

    # 7 & 8. M6_001 (PDB 25CM) & M6_002 (PDB 27EA): UNIFIED structural-role coloring!
    # Both use cool slate flanking scaffold + terracotta coral designed loop!
    m6_targets = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M6_public.jsonl").read_text().splitlines() if l.strip()}
    for tid, fn_out, yaw, pitch in [
        ("M6_001", "M6_001_astra.png", 0.45, 0.35),
        ("M6_002", "M6_002_astra.png", 0.55, 0.30),
    ]:
        t = m6_targets[tid]
        pred = find_pred("trackA_aihub_gpt-6.3-astra_M6.jsonl", tid, 0)
        res_ctx = parse_protein_atoms(t["context_minimal_pdb"])
        res_lp = parse_protein_atoms(pred["loop_pdb"])
        lay_ctx, at_ctx = make_protein_layer(res_ctx, layer_idx=0, name="Scaffold")
        lay_lp, at_lp = make_protein_layer(res_lp, layer_idx=1, name="Loop")
        lays_m6, at_m6 = center_struct([lay_ctx, lay_lp], at_ctx + at_lp)
        jobs.append(dict(name=fn_out, layers=lays_m6, atoms=at_m6, palette=[C_SLATE, C_CORAL], positionColors={}, yaw=yaw, pitch=pitch, roll=0.0, zoom=1.08))

    # 9. M5_001 (Three-Helix Bundle)
    p_m501 = find_pred("trackA_aihub_gpt-6.3-astra_M5.jsonl", "M5_001", 0)
    res_m501 = parse_protein_atoms(p_m501["pdb"])
    lay_m501, at_m501 = make_protein_layer(res_m501)
    lays_m501, at_m501 = center_struct([lay_m501], at_m501)
    jobs.append(dict(name="M5_001_astra.png", layers=lays_m501, atoms=at_m501, palette=[C_COBALT], positionColors={}, yaw=0.45, pitch=0.22, roll=0.0, zoom=1.10))

    # 10. M7_001 (PDB 21BZ Motif)
    p_m701 = find_pred("trackA_aihub_gpt-6.3-astra_M7.jsonl", "M7_001", 0)
    res_m701 = parse_protein_atoms(p_m701["pdb"])
    mp_m701 = [i - 1 for i in p_m701["motif_placement_1based"]]
    lay_m701, at_m701 = make_protein_layer(res_m701)
    lays_m701, at_m701 = center_struct([lay_m701], at_m701)
    pc_m701 = {0: {int(i): rgb_shades(C_CORAL) for i in mp_m701}}
    jobs.append(dict(name="M7_001_astra.png", layers=lays_m701, atoms=at_m701, palette=[C_COBALT], positionColors=pc_m701, yaw=0.50, pitch=0.42, roll=0.0, zoom=1.08))

    # ==========================================================================
    # NEW REAL 2026 BENCHMARK ENTITY THUMBNAILS (Fig. 2a — replacing AI sculptures!)
    # ==========================================================================
    # 11. Entity Protein: Real 2026 PDB M1_007 (64-res mixed alpha/beta fold)
    m1_rows = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M1_public.jsonl").read_text().splitlines() if l.strip()}
    res_eprot = parse_protein_atoms(m1_rows["M1_007"]["minimal_pdb"])
    ss_eprot = assign_dssp_ss(res_eprot)
    lay_eprot, at_eprot = make_protein_layer(res_eprot, ss_override=ss_eprot)
    lays_eprot, at_eprot = center_struct([lay_eprot], at_eprot)
    pc_eprot = {0: {i: rgb_shades(C_JADE if s == "E" else (C_COBALT if s == "H" else C_SLATE)) for i, s in enumerate(ss_eprot)}}
    jobs.append(dict(name="entity_protein.png", layers=lays_eprot, atoms=at_eprot, palette=[C_COBALT], positionColors=pc_eprot, yaw=0.72, pitch=0.30, roll=0.10, zoom=1.10))

    # 12. Entity RNA: Real 2026 PDB M2_001 (20-nt folded RNA stem-loop with ribose rings)
    m2_rows = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M2_public.jsonl").read_text().splitlines() if l.strip()}
    lay_erna, at_erna = make_na_layer(parse_na_atoms(m2_rows["M2_001"]["minimal_pdb"]), kind="RNA")
    lays_erna, at_erna = center_struct([lay_erna], at_erna)
    jobs.append(dict(name="entity_rna.png", layers=lays_erna, atoms=at_erna, palette=[C_JADE], positionColors={}, yaw=0.65, pitch=0.30, roll=0.95, zoom=1.10))

    # 13. Entity DNA: Real 2026 dsDNA double helix from M3_001 (10-bp unmasked helical segment with stacked base-pair rungs!)
    m3_rows = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M3_public.jsonl").read_text().splitlines() if l.strip()}
    dna_b_all = parse_na_atoms(m3_rows["M3_001"]["minimal_pdb"], chain_filter="B")
    dna_c_all = parse_na_atoms(m3_rows["M3_001"]["minimal_pdb"], chain_filter="C")
    # Pick residues 10..18 on B and 10..18 on C (interlocked unmasked 9-bp B-DNA duplex!)
    dna_b = dna_b_all[9:]
    dna_c = dna_c_all[9:]
    lay_db, at_db = make_na_layer(dna_b, layer_idx=0, kind="DNA", name="DNA (B)")
    lay_dc, at_dc = make_na_layer(dna_c, layer_idx=1, kind="DNA", name="DNA (C)")
    lays_edna, at_edna = center_struct([lay_db, lay_dc], at_db + at_dc)
    jobs.append(dict(name="entity_dna.png", layers=lays_edna, atoms=at_edna, palette=[C_COBALT, C_DNA2], positionColors={}, yaw=0.30, pitch=0.15, roll=1.25, zoom=1.14))

    # 14. Entity Small Molecule: Pure 3D CPK ball-and-stick of Astra's passing 2026 ligand from M11_001 (zero floating fragments!)
    p_m11 = find_pred("trackA_aihub_gpt-6.3-astra_M11.jsonl", "M11_001", 0)
    mol11 = Chem.RemoveHs(Chem.MolFromMolBlock(p_m11["sdf"]))
    conf11 = mol11.GetConformer()
    lig_pos = np.array([[conf11.GetAtomPosition(i).x, conf11.GetAtomPosition(i).y, conf11.GetAtomPosition(i).z]
                        for i in range(mol11.GetNumAtoms())], dtype=float)
    lig_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol11.GetBonds()]
    lig_syms = [a.GetSymbol() for a in mol11.GetAtoms()]
    lig_radii = [0.46 if s == "C" else 0.54 for s in lig_syms]
    lay_l11, at_l11 = make_ligand_layer(lig_pos, lig_bonds, lig_radii, layer_idx=0, name="Ligand")
    lays_sm, at_sm = center_struct([lay_l11], at_l11)
    pc_sm = {0: {i: rgb_shades(cpk_color(s)) for i, s in enumerate(lig_syms)}}
    jobs.append(dict(name="entity_smallmol.png", layers=lays_sm, atoms=at_sm, palette=[C_CORAL], positionColors=pc_sm, yaw=0.35, pitch=0.25, roll=1.55, zoom=1.18))

    # ==========================================================================
    # REAL 3D PHARMACOPHORE POCKET COMPARISON (M4_001 / PDB 27SH — ZERO FALLBACK!)
    # Astra: exact <= 1.00 A conformer matching all 6/6 pharmacophore sites (0 clashes).
    # DiffSBDD: failed pre-alignment family check (only 4/6 families); render its 3D ligand
    # cleanly in the pocket with neutral target-site markers (NO fabricated spatial misses!).
    # ==========================================================================
    m4_rows = {json.loads(l)["target_id"]: json.loads(l) for l in (DATA_M / "M4_public.jsonl").read_text().splitlines() if l.strip()}
    m4_t = m4_rows["M4_001"]
    pharms = m4_t["pharmacophore_points"]
    pharm_xyz = np.array([p["xyz"] for p in pharms], dtype=float)
    pharm_ctr = pharm_xyz.mean(0)
    res_p4_raw = [r for r in parse_protein_atoms(m4_t["pocket_minimal_pdb"])
                  if np.linalg.norm(r[1]["CA"] - pharm_ctr) <= 10.5]
    res_p4 = []
    seg = []
    for r in res_p4_raw:
        if not seg or (r[0] - seg[-1][0] == 1 and np.linalg.norm(r[1]["CA"] - seg[-1][1]["CA"]) < 4.7):
            seg.append(r)
        else:
            if len(seg) >= 4:
                res_p4.extend(seg)
            seg = [r]
    if len(seg) >= 4:
        res_p4.extend(seg)

    # 1. Astra: strictly verified 6/6 <= 1.00 A using exact gates.py Hungarian alignment (ZERO fallback!)
    lpos_a, lbonds_a, lsyms_a, matched_a, rmsd_a = align_smiles_to_pharms("Nc1ccc(C(=O)Nc2ccc3c(n2)CCNC3=O)cc1", pharms, require_exact_6=True)
    print(f"[M4_001 Astra] Exact gates.py 6/6 alignment verified: RMSD={rmsd_a:.3f} A")
    lradii_a = [0.40 if s == "C" else 0.46 for s in lsyms_a]
    pradii = [0.58] * len(pharms)
    lay_pk, at_pk = make_protein_layer(res_p4, layer_idx=0, name="Pocket")
    lay_lg, at_lg = make_ligand_layer(lpos_a, lbonds_a, lradii_a, layer_idx=1, name="Ligand")
    lay_ph, at_ph = make_spheres_layer(pharm_xyz, pradii, layer_idx=2, name="Pharms")
    lays_a, at_a = center_struct([lay_pk, lay_lg, lay_ph], at_pk + at_lg + at_ph, center_override=pharm_ctr)
    pc_a = {
        1: {i: rgb_shades(cpk_color(s)) for i, s in enumerate(lsyms_a)},
        2: {i: rgb_shades(C_JADE) for i in range(len(pharms))},
    }
    jobs.append(dict(name="M4_001_astra_3d.png", layers=lays_a, atoms=at_a, palette=[C_POCKET, C_COBALT, C_JADE], positionColors=pc_a, yaw=1.18, pitch=0.42, roll=0.15, zoom=1.22))

    # 2. DiffSBDD: show MMFF 3D conformer centered in pocket + neutral slate-grey target sites (no fabricated spatial hit/miss coloring!)
    lpos_d, lbonds_d, lsyms_d, _, _ = align_smiles_to_pharms("CC1=CC(F)C(CNC(=O)CCC(C)F)=CC1=O", pharms, require_exact_6=False)
    lradii_d = [0.40 if s == "C" else 0.46 for s in lsyms_d]
    C_NEUTRAL = [168, 174, 184]
    lay_pk2, at_pk2 = make_protein_layer(res_p4, layer_idx=0, name="Pocket")
    lay_lg2, at_lg2 = make_ligand_layer(lpos_d, lbonds_d, lradii_d, layer_idx=1, name="Ligand")
    lay_ph2, at_ph2 = make_spheres_layer(pharm_xyz, [0.48] * len(pharms), layer_idx=2, name="Pharms")
    lays_d, at_d = center_struct([lay_pk2, lay_lg2, lay_ph2], at_pk2 + at_lg2 + at_ph2, center_override=pharm_ctr)
    pc_d = {
        1: {i: rgb_shades(cpk_color(s)) for i, s in enumerate(lsyms_d)},
        2: {i: rgb_shades(C_NEUTRAL) for i in range(len(pharms))},
    }
    jobs.append(dict(name="M4_001_diffsbdd_3d.png", layers=lays_d, atoms=at_d, palette=[C_POCKET, C_COBALT, C_NEUTRAL], positionColors=pc_d, yaw=1.18, pitch=0.42, roll=0.15, zoom=1.22))

    return jobs


def main():
    cartoon_js = (CX_DIR / "cartoon.js").read_text()
    # Extension 1: render observed RNA sugar pentagons even on backbone-only RNA specs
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
    # Extension 2: render Ligand ball-and-stick & 3D pharmacophore spheres cleanly with same ChimeraX shading!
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
    jobs = build_jobs()

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  html, body {{ margin:0; padding:0; background:transparent; }}
  #c {{ width: 960px; height: 760px; display: block; background: transparent; }}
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
    layers: job.layers,
    atoms: job.atoms,
    palette: job.palette,
    on: on,
    yaw: job.yaw,
    pitch: job.pitch,
    roll: job.roll,
    zoom: job.zoom,
    view: 'cartoon',
    quick: false,
    meshes: meshes,
    positionColors: pc,
  }});
  return document.getElementById('c').toDataURL('image/png');
}};
</script></body></html>"""

    tmp_html = pathlib.Path("/tmp/cx_render_harness.html")
    tmp_html.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1000, "height": 800})
        page.goto(f"file://{tmp_html}", wait_until="load")
        for job in jobs:
            data_url = page.evaluate("s => window.renderJob(JSON.parse(s))", json.dumps(job))
            png_bytes = base64.b64decode(data_url.split(",", 1)[1])
            im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            a = np.array(im.split()[-1])
            ys, xs = np.where(a > 8)
            pad = 18
            x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            x1, y1 = min(im.width, int(xs.max()) + 1 + pad), min(im.height, int(ys.max()) + 1 + pad)
            cropped = im.crop((x0, y0, x1, y1))
            out_p = OUT_DIR / job["name"]
            cropped.save(out_p)
            print(f"[cx-cartoon] saved {out_p.name} ({cropped.width}x{cropped.height})")
        browser.close()
    print(f"ALL {len(jobs)} CHIMERAX/COMPLEXMPNN REAL-3D RENDERS COMPLETE!")


if __name__ == "__main__":
    main()
