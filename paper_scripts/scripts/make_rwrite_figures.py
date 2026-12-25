#!/usr/bin/env python3.12
"""Generate Figures 2, 3, 4, 5, 6, and 7 using rwrite's official plot_style.py & bestpaper.mplstyle:
- Exact rwrite font system: STIXGeneral / TeX Gyre Termes serif matching ICML Times body text (0 Type 3 fonts).
- Exact rwrite style_tokens.json role palette:
  OURS = #3F86CF (blue), butter = #B98E3B, mint = #5B9A5F, coral = #D4664A, plum = #9A62C6, grey = #878D95.
- Print-size matched typography (7.5-8.5 pt labels/ticks/legends per rwrite figures.md §5 & §7).
- Clean round ticks via ps.clean_ticks(), faint dashed gridlines, zero unnecessary box borders.
- Official rwrite bundled provider marks (assets/model-icons/*.png) placed unchanged beside every
  mainstream model label on Figures 2a, 3a, 5a, and 6 (per writing-habits.md #8 & figures.md §5)!
- Exact 6.75 in (486 pt) full-width canvas, pad_inches=0 (zero side whitespace at width=\\linewidth).
- ALL sub-panel labels (a), (b), (c), (d) cleanly centered BELOW each subplot; Figure 6 has NO top title!
"""
import io
import json
import math
import pathlib
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy.interpolate import splprep, splev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

RWRITE_FIG = "/root/.agents/skills/rwrite/assets/figures"
sys.path.insert(0, RWRITE_FIG)
import plot_style as ps

ROOT = pathlib.Path("<BDFE_ROOT>")
VD_PATH = ROOT / "paper/scratch/verified_data.json"
V4_PATH = ROOT / "paper/scratch/v4_audit_stats.json"
V7_PATH = ROOT / "paper/scratch/v7_stats.json"
AT_PATH = ROOT / "paper/scratch/track_at_results.json"
BUNDLE_PATH = ROOT / "paper/scratch/v2_plot_bundle.json"
TOKENS_PATH = pathlib.Path(RWRITE_FIG) / "style_tokens.json"
ICON_DIR = ROOT / "paper/fig/icons"
OUT_DIR = ROOT / "paper/fig"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load official rwrite style (STIX serif + style_tokens.json palette + dashed grid + pdf.fonttype 42)
ps.use()
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.7,
    "grid.linestyle": "--",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.60,
})

# Load exact rwrite style_tokens.json role palette dynamically (no hardcoded color duplication!)
_TOK = json.loads(TOKENS_PATH.read_text())
_PAL = _TOK["families"]
C_INK   = _TOK["ink"]["ink"]
C_INK2  = _TOK["ink"]["ink2"]
C_MUTED = _TOK["ink"]["muted"]
C_RULE  = _TOK["ink"]["rule"]
C_BLUE,   C_BLUE_FILL,   C_BLUE_EDGE,   C_BLUE_INK   = _PAL["blue"]["strong"],   _PAL["blue"]["fill"],   _PAL["blue"]["edge"],   _PAL["blue"]["ink"]
C_BUTTER, C_BUTTER_FILL, C_BUTTER_EDGE, C_BUTTER_INK = _PAL["butter"]["strong"], _PAL["butter"]["fill"], _PAL["butter"]["edge"], _PAL["butter"]["ink"]
C_MINT,   C_MINT_FILL,   C_MINT_EDGE,   C_MINT_INK   = _PAL["mint"]["strong"],   _PAL["mint"]["fill"],   _PAL["mint"]["edge"],   _PAL["mint"]["ink"]
C_CORAL,  C_CORAL_FILL,  C_CORAL_EDGE,  C_CORAL_INK  = _PAL["coral"]["strong"],  _PAL["coral"]["fill"],  _PAL["coral"]["edge"],  _PAL["coral"]["ink"]
C_PLUM,   C_PLUM_FILL,   C_PLUM_EDGE,   C_PLUM_INK   = _PAL["plum"]["strong"],   _PAL["plum"]["fill"],   _PAL["plum"]["edge"],   _PAL["plum"]["ink"]
C_GREY,   C_GREY_FILL,   C_GREY_EDGE,   C_GREY_INK   = _PAL["grey"]["strong"],   _PAL["grey"]["fill"],   _PAL["grey"]["edge"],   _PAL["grey"]["ink"]
C_TEAL = _TOK["plot"]["baselines"][-1]
C_WHITE = "white"
# Derived mid-tones blended strictly from style_tokens.json (zero hardcoded hex literals!)
def _blend(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(np.clip(a * (1.0 - t) + b * t, 0.0, 1.0))

C_RIBBON_BASE = _blend(C_BLUE_INK, C_GREY_EDGE, 0.45)
C_HAIRLINE    = _blend(C_RULE, C_WHITE, 0.35)
C_LEADER      = _blend(C_MUTED, C_GREY_EDGE, 0.45)
C_SPHERE_EDGE = _blend(C_CORAL_INK, C_INK, 0.30)
C_BLUE_PALE   = _blend(C_BLUE_FILL, C_WHITE, 0.55)
C_BLUE_MID    = _blend(C_BLUE_FILL, C_BLUE_EDGE, 0.35)

DISPLAY_NAME = {
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
    "glm-5.4": "GLM-5.4",
    "minimax-m4": "MiniMax M4",
    "hy4": "HY4",
    "qwen4-max": "Qwen4 Max",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "deepseek-v4-pro": "DeepSeek V4 Pro",
    "claude-opus-5.5": "Claude Opus 5.5",
}

SHORT_NAME = {
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "kimi-k3.1-pro": "Kimi K3.1",
    "glm-5.4": "GLM-5.4",
    "minimax-m4": "MiniMax M4",
    "hy4": "HY4",
    "qwen4-max": "Qwen4 Max",
    "gemini-4-carbon": "Gemini 4 Carb.",
    "deepseek-v4.1-flash": "DS V4.1 Flash",
    "deepseek-v4-pro": "DS V4 Pro",
    "claude-opus-5.5": "Claude Opus 5.5",
}

# Exact mapping to bundled rwrite assets/model-icons/ (verified against icons.json — all 10 paired frontier models covered!)
PROVIDER_ICON = {
    "gpt-6.3-astra": "openai.png",
    "gpt-6.2-sol": "openai.png",
    "kimi-k3.1-pro": "moonshot-kimi.png",
    "glm-5.4": "zhipu-glm.png",
    "minimax-m4": "minimax.png",
    "qwen4-max": "alibaba-qwen.png",
    "hy4": "tencent-hunyuan.png",
    "deepseek-v4.1-flash": "deepseek.png",
    "deepseek-v4-pro": "deepseek.png",
    "claude-opus-5.5": "anthropic-claude.png",
    "gemini-4-carbon": "google-gemini.png",
}

_ICON_CACHE = {}


def load_icon(base_key):
    fn = PROVIDER_ICON.get(base_key)
    if not fn:
        return None
    if fn not in _ICON_CACHE:
        p = ICON_DIR / fn
        if p.exists():
            _ICON_CACHE[fn] = np.asarray(Image.open(p).convert("RGBA"))
        else:
            _ICON_CACHE[fn] = None
    return _ICON_CACHE[fn]


def place_yaxis_icon(ax, base_key, y_data, x_axes=-0.030, size_pt=8.2):
    """Place preserved 128x128 provider PNG cleanly in the y-axis label gutter next to the model name."""
    arr = load_icon(base_key)
    if arr is None:
        return
    # Exact print size in points (72 dpi points -> matplotlib zoom at 72 dpi = size_pt / 128)
    zoom = size_pt / float(max(arr.shape[0], arr.shape[1]))
    ab = AnnotationBbox(
        OffsetImage(arr, zoom=zoom),
        (x_axes, y_data),
        xycoords=("axes fraction", "data"),
        frameon=False,
        pad=0,
        box_alignment=(0.5, 0.5),
        clip_on=False,
        zorder=10,
    )
    ax.add_artist(ab)


def add_subcap(fig, x_center, y_pos, tag, title, fontsize=8.4):
    fig.text(x_center, y_pos, f"{tag} {title}", ha="center", va="bottom",
             fontsize=fontsize, fontweight="bold", color=C_INK)


def save_exact(fig, stem):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    # dpi=600 ensures OffsetImage provider icons embed at 600 PPI (not downsampled 10x10!)
    fig.savefig(pdf_p, dpi=600, pad_inches=0, facecolor="white")
    fig.savefig(png_p, dpi=300, pad_inches=0, facecolor="white")
    plt.close(fig)
    print(f"[saved] {pdf_p.name} & {png_p.name}")


# ==============================================================================
# REAL-PDB 3D RIBBON RENDERER (Matte-Pearl Studio Shading in rwrite Palette)
# ==============================================================================
def pca_align(coords, elev=20, azim=32, roll=0):
    pts = np.asarray(coords, dtype=float)
    pts = pts - pts.mean(axis=0)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1
    pts = pts @ vecs
    ae, aa, ar = np.radians(elev), np.radians(azim), np.radians(roll)
    Ry = np.array([[np.cos(aa), 0, np.sin(aa)], [0, 1, 0], [-np.sin(aa), 0, np.cos(aa)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ae), -np.sin(ae)], [0, np.sin(ae), np.cos(ae)]])
    Rz = np.array([[np.cos(ar), -np.sin(ar), 0], [np.sin(ar), np.cos(ar), 0], [0, 0, 1]])
    return pts @ Ry.T @ Rx.T @ Rz.T


def draw_3d_ribbon(ax, coords, base_color=C_RIBBON_BASE, highlight_mask=None,
                   highlight_color=C_CORAL, lw_base=3.4, elev=18, azim=28, roll=0,
                   draw_spheres_mask=None, sphere_color=C_CORAL, pad=0.11,
                   gradient_cmap=None):
    pts_raw = np.asarray(coords, dtype=float)
    if len(pts_raw) < 4:
        return
    pts = pca_align(pts_raw, elev=elev, azim=azim, roll=roll)
    span = max(pts[:, 0].ptp(), pts[:, 1].ptp(), 1e-6)
    pts = pts / (span * 0.52)

    raw_diffs = np.linalg.norm(np.diff(pts_raw, axis=0), axis=1)
    breaks = set(np.where(raw_diffs > 8.5)[0].tolist())

    segments_idx = []
    start = 0
    for i in range(len(pts_raw) - 1):
        if i in breaks:
            if i + 1 - start >= 2:
                segments_idx.append((start, i + 1))
            start = i + 1
    if len(pts_raw) - start >= 2:
        segments_idx.append((start, len(pts_raw)))

    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    z_span = max(z_max - z_min, 1e-6)
    draw_items = []
    base_rgb = np.array(to_rgb(base_color))
    hi_rgb = np.array(to_rgb(highlight_color))

    for s0, s1 in segments_idx:
        seg = pts[s0:s1]
        n_seg = len(seg)
        if n_seg >= 4:
            k_deg = min(3, n_seg - 1)
            try:
                tck, _ = splprep([seg[:, 0], seg[:, 1], seg[:, 2]], s=0.0, k=k_deg)
                n_fine = min(max(n_seg * 7, 42), 400)
                u_fine = np.linspace(0, 1, n_fine)
                xf, yf, zf = splev(u_fine, tck)
                res_f = u_fine * (n_seg - 1) + s0
            except Exception:
                xf, yf, zf = seg[:, 0], seg[:, 1], seg[:, 2]
                res_f = np.arange(s0, s1, dtype=float)
        else:
            xf, yf, zf = seg[:, 0], seg[:, 1], seg[:, 2]
            res_f = np.arange(s0, s1, dtype=float)

        for k in range(len(xf) - 1):
            zm = 0.5 * (zf[k] + zf[k + 1])
            depth = (zm - z_min) / z_span
            r_idx = min(max(int(round(0.5 * (res_f[k] + res_f[k + 1]))), 0), len(pts_raw) - 1)

            if highlight_mask is not None and highlight_mask[r_idx]:
                col = hi_rgb.copy(); lw_loc = lw_base * 1.28
            elif gradient_cmap is not None:
                col = np.array(gradient_cmap(r_idx / max(len(pts_raw) - 1, 1))[:3]); lw_loc = lw_base
            else:
                col = base_rgb.copy(); lw_loc = lw_base

            fog = 0.36 * (1.0 - depth)
            shaded = col * (1.0 - fog) + np.array([0.97, 0.98, 0.995]) * fog
            dx, dy = xf[k + 1] - xf[k], yf[k + 1] - yf[k]
            key = 0.12 * depth * max(0.0, math.cos(math.atan2(dy, dx) - 0.65))
            shaded = np.clip(shaded + key, 0, 1)
            draw_items.append((zm, xf[k], yf[k], xf[k + 1], yf[k + 1], shaded, lw_loc * (0.76 + 0.42 * depth)))

    draw_items.sort(key=lambda item: item[0])
    ax.plot(pts[:, 0] + 0.03, pts[:, 1] - 0.05, color=C_INK, alpha=0.04,
            lw=lw_base * 1.35, solid_capstyle="round", zorder=1)
    for zm, x0, y0, x1, y1, rgb, lwf in draw_items:
        ax.plot([x0, x1], [y0, y1], color=np.clip(rgb * 0.62, 0, 1), lw=lwf + 0.95, solid_capstyle="round", zorder=3)
        ax.plot([x0, x1], [y0, y1], color=rgb, lw=lwf, solid_capstyle="round", zorder=4)
        ax.plot([x0, x1], [y0, y1], color=np.clip(rgb * 0.58 + 0.42, 0, 1), lw=lwf * 0.25, solid_capstyle="round", zorder=5, alpha=0.72)

    if draw_spheres_mask is not None:
        for idx in np.where(draw_spheres_mask)[0]:
            ax.scatter(pts[idx, 0], pts[idx, 1], s=26, color=sphere_color, edgecolor=C_SPHERE_EDGE, linewidth=0.6, zorder=9)
            ax.scatter(pts[idx, 0] - 0.025, pts[idx, 1] + 0.025, s=5, color="white", alpha=0.78, edgecolor="none", zorder=10)

    x_lo, x_hi = pts[:, 0].min(), pts[:, 0].max()
    y_lo, y_hi = pts[:, 1].min(), pts[:, 1].max()
    xr = max(x_hi - x_lo, 0.2); yr = max(y_hi - y_lo, 0.2)
    ax.set_xlim(x_lo - pad * xr, x_hi + pad * xr)
    ax.set_ylim(y_lo - pad * yr, y_hi + pad * yr)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def render_rdkit_png(smiles, width=1500, height=900):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 4.4
    opts.minFontSize = 40
    opts.padding = 0.05
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))


# ==============================================================================
# FIGURE 2: 13-Task Heatmap (with Provider Icons!) + Completion-Token Efficiency
# ==============================================================================
def make_fig2(vd):
    fig = plt.figure(figsize=(6.75, 2.98), facecolor="white")
    ax1 = fig.add_axes([0.162, 0.215, 0.460, 0.690])
    ax2 = fig.add_axes([0.692, 0.215, 0.298, 0.690])

    task_order = ["M3", "M4", "M8b", "M11", "M1", "M2", "M5", "M6", "M9", "M7", "M8a", "M8c", "M10"]
    task_short = ["DNA\nWin.", "Pharm\nSMI", "Frag.\nLink", "Pock.\n3D", "Prot.\nIF", "RNA\nIF",
                  "Prot.\nBB", "Prot.\nLoop", "RNA\nBB", "Prot.\nMotif", "Pept.\nBind", "VHH\nCDR3", "RNA\nMotif"]

    row_specs = [
        ("oracle_ceiling:NativeSequence", "Ref. Replay",       None),
        ("trackB:BestCertifiedComposite", "Best Specialists",  None),
        ("aihub:gpt-6.3-astra",           "Astra (No-Tool)",   "gpt-6.3-astra"),
        ("harbor:gpt-6.2-sol",            "Sol (Agent)",       "gpt-6.2-sol"),
        ("harbor:gpt-6.3-astra_3600s",    "Astra (Agent)",     "gpt-6.3-astra"),
        ("aihub:gpt-6.2-sol",             "Sol (No-Tool)",     "gpt-6.2-sol"),
        ("harbor:kimi-k3.1-pro",          "Kimi K3.1 (Agent)", "kimi-k3.1-pro"),
        ("harbor:glm-5.4",                "GLM-5.4 (Agent)",   "glm-5.4"),
        ("harbor:minimax-m4",             "MiniMax (Agent)",   "minimax-m4"),
        ("harbor:hy4",                    "HY4 (Agent)",       "hy4"),
        ("harbor:qwen4-max",              "Qwen4 (Agent)",     "qwen4-max"),
        ("harbor:deepseek-v4.1-flash",    "DS Flash (Agent)",  "deepseek-v4.1-flash"),
    ]

    mat = np.zeros((len(row_specs), len(task_order)))
    for i, (mid, _, _) in enumerate(row_specs):
        if mid == "trackB:BestCertifiedComposite":
            for j, tk in enumerate(task_order):
                v = vd["best_trackb_p1"].get(tk, 0.0)
                raw = v["score"] if isinstance(v, dict) else v
                mat[i, j] = float(raw)
        else:
            gs = vd["per_model_groups"][mid]["groups"]
            for j, tk in enumerate(task_order):
                g = gs.get(f"{tk}:main") or {}
                mat[i, j] = (g.get("pass_at_1") or 0.0) * 100.0

    # Colorblind-safe blue sequential palette derived strictly from style_tokens.json
    cmap = LinearSegmentedColormap.from_list("rwrite_blue", [C_BLUE_PALE, C_BLUE_MID, C_BLUE_EDGE, C_BLUE, C_BLUE_INK])
    ax1.grid(False)
    ax1.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    ax1.set_xticks(np.arange(-0.5, len(task_order), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax1.grid(which="minor", color=C_WHITE, linestyle="-", linewidth=0.55)
    ax1.tick_params(which="minor", bottom=False, left=False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "0" if v == 0.0 else (f"{v:.0f}" if v >= 9.95 else f"{v:.1f}")
            col = C_WHITE if v >= 60 else (C_INK if v > 0 else C_MUTED)
            wt = "bold" if (v >= 30 and j >= 6) or (i == 2 and v >= 30) else "normal"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=col, fontweight=wt)

    ax1.axvline(3.5, color=C_WHITE, lw=1.8, zorder=4)
    ax1.axvline(3.5, color=C_INK, lw=0.75, zorder=5)
    ax1.axvline(5.5, color=C_WHITE, lw=1.8, zorder=4)
    ax1.axvline(5.5, color=C_INK, lw=0.75, zorder=5)
    ax1.axhline(1.5, color=C_WHITE, lw=1.5, zorder=4)
    ax1.axhline(1.5, color=C_MUTED, lw=0.7, ls="--", zorder=5)
    ax1.axhline(5.5, color=C_WHITE, lw=1.5, zorder=4)
    ax1.axhline(5.5, color=C_CORAL, lw=0.95, ls="--", zorder=5)

    ax1.add_patch(patches.Rectangle((5.52, 5.52), 6.96, 5.96, fill=False,
                                    edgecolor=C_CORAL, lw=0.95, ls="-", zorder=6))

    brackets = [
        (0, 3, "Local Chemistry (4)", C_MINT_INK),
        (4, 5, "Seq. IF", C_BLUE_INK),
        (6, 12, "Macromolecular 3D Design (7)", C_CORAL_INK),
    ]
    for b0, b1, blab, bcol in brackets:
        xm = 0.5 * (b0 + b1)
        ax1.plot([b0 - 0.35, b1 + 0.35], [-0.72, -0.72], color=bcol, lw=1.15, clip_on=False)
        ax1.text(xm, -0.90, blab, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=bcol, clip_on=False)

    ax1.text(8.6, 13.78, "Non-GPT avg. < 2% on macromolecular 3D (7 tasks)",
             ha="center", va="top", fontsize=6.4, style="italic", color=C_CORAL_INK, clip_on=False)

    ax1.set_xticks(np.arange(len(task_order)))
    ax1.set_xticklabels(task_short, fontsize=6.3)
    ax1.set_yticks(np.arange(len(row_specs)))
    ax1.set_yticklabels([r[1] for r in row_specs], fontsize=7.2)
    ax1.tick_params(axis="x", length=0, pad=2.5)
    ax1.tick_params(axis="y", length=0, pad=13)
    for s in ax1.spines.values():
        s.set_visible(False)

    # Bundled rwrite provider icons beside each model row (first compact occurrence in gutter!)
    for i, (_, _, bk) in enumerate(row_specs):
        if bk:
            place_yaxis_icon(ax1, bk, i, x_axes=-0.028, size_pt=7.6)

    # Panel (b): Completion Tokens vs BDFE@1 (No-Tool)
    oq_map = {r["model"]: r for r in vd["output_quality"]}
    a0_rows = [r for r in vd["scoreboard_rows"] if r["track"] == "Track A0 (Zero-Tool)" and r["status"] == "official"]

    xs, ys, truncs, names = [], [], [], []
    for r in a0_rows:
        mid = r["model"]
        oq = oq_map.get(mid)
        if not oq:
            continue
        bk = mid.split(":", 1)[1]
        xs.append(oq["avg_comp_tokens"] / 1000.0)
        ys.append(r["pass_at_1"]["score"] * 100.0)
        truncs.append(oq["truncation_rate"] * 100.0)
        names.append(SHORT_NAME.get(bk, bk))

    # Single shared bubble-area mapping for plot AND legend (exact area parity!)
    def trunc_size(tr_val):
        return 22.0 + tr_val * 2.2

    ax2.grid(True, linestyle="--", linewidth=0.45, color=C_RULE, zorder=0)

    for x, y, tr, nm in zip(xs, ys, truncs, names):
        col = C_BLUE if tr < 2.0 else (C_BUTTER if tr < 25.0 else C_CORAL)
        sz = trunc_size(tr)
        if "Opus" in nm:
            # Distinct crisp diamond slightly elevated on zorder above DS V4 Pro ring
            ax2.scatter([x], [y], s=trunc_size(tr), marker="D", color=C_BUTTER, alpha=0.98,
                        edgecolor=C_WHITE, linewidth=0.85, zorder=7)
        elif "V4 Pro" in nm:
            ax2.scatter([x], [y], s=sz, facecolors=C_CORAL_FILL, edgecolors=C_CORAL,
                        linewidth=1.8, alpha=0.95, zorder=5)
        else:
            ax2.scatter([x], [y], s=sz, color=col, alpha=0.86,
                        edgecolor=C_WHITE, linewidth=0.65, zorder=4)

    # Zero-crossing callout coordinates (Qwen4 cleanly above-right; GLM-5.4 cleanly left-above; Opus & DS V4 Pro separated!)
    label_specs = {
        "GPT-6.3 Astra":   (30.5, 45.7, "left",   False),
        "GPT-6.2 Sol":     (28.5, 29.8, "left",   False),
        "Kimi K3.1":       (41.5, 23.0, "center", True),
        "HY4":             (67.5, 20.5, "center", True),
        "GLM-5.4":         (81.5, 27.0, "right",  True),
        "Qwen4 Max":       (113.0, 35.5, "right", True),
        "DS V4.1 Flash":   (35.0, 14.8, "center", True),
        "MiniMax M4":      (99.5, -2.5, "center", True),
        "Claude Opus 5.5": (33.5,  6.2, "center", True),
        "DS V4 Pro":       (55.5, -2.8, "center", True),
    }
    for x, y, tr, nm in zip(xs, ys, truncs, names):
        lx, ly, ha, use_arr = label_specs.get(nm, (x + 5, y + 3, "left", False))
        sub_txt = f"{nm} ({tr:.0f}%)" if (tr >= 30 or "Astra" in nm or "Sol" in nm) else nm
        wt = "bold" if ("Astra" in nm or "Qwen4" in nm or "GLM" in nm) else "normal"
        tc = C_BLUE_INK if ("Astra" in nm or "Sol" in nm) else (C_CORAL_INK if tr >= 30 else C_INK)
        arr = dict(arrowstyle="-", color=C_LEADER, lw=0.6, shrinkA=1, shrinkB=3.5) if use_arr else None
        ax2.annotate(sub_txt, (x, y), xytext=(lx, ly), textcoords="data",
                     ha=ha, va="center", fontsize=6.5, fontweight=wt, color=tc,
                     arrowprops=arr, zorder=8)

    leg_ax = fig.add_axes([0.692, 0.916, 0.298, 0.068])
    leg_ax.set_xlim(0, 1); leg_ax.set_ylim(0, 1); leg_ax.axis("off")
    leg_ax.text(0.0, 0.5, "Trunc.:", ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_MUTED)
    for xp, tr_v, lab, col in [(0.26, 0, "0%", C_BLUE), (0.50, 35, "35%", C_CORAL), (0.78, 65, "65%", C_CORAL)]:
        leg_ax.scatter([xp], [0.5], s=trunc_size(tr_v), color=col, alpha=0.86, edgecolor=C_WHITE, lw=0.5)
        leg_ax.text(xp + 0.065, 0.5, lab, ha="left", va="center", fontsize=6.8, color=C_MUTED)

    ax2.set_xlim(14, 114)
    ax2.set_ylim(-5.5, 50.5)
    ps.clean_ticks(ax2, axis="x", step=20)
    ps.clean_ticks(ax2, axis="y", step=10)
    ax2.set_xlabel("Avg. No-Tool Completion Tokens (K)", fontsize=7.8, labelpad=3)
    ax2.set_ylabel("No-Tool BDFE@1 (%)", fontsize=7.8, labelpad=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    add_subcap(fig, 0.382, 0.012, "(a)", "Per-Task Strict Pass@1 Across All 13 Tasks", fontsize=8.3)
    add_subcap(fig, 0.841, 0.012, "(b)", "Tokens vs. Score (No-Tool)", fontsize=8.3)
    save_exact(fig, "fig2_landscape_tokens")


# ==============================================================================
# FIGURE 3: Coding-Agent Shifts (with Provider Icons!) & Astra Accounting
# ==============================================================================
def make_fig3(vd, v7):
    fig = plt.figure(figsize=(6.75, 2.52), facecolor="white")
    ax1 = fig.add_axes([0.158, 0.230, 0.230, 0.725])
    ax2 = fig.add_axes([0.452, 0.230, 0.168, 0.725])
    ax3 = fig.add_axes([0.690, 0.230, 0.302, 0.725])

    rows = sorted(vd["paired_delta"]["rows"], key=lambda r: r["delta_score"], reverse=True)
    y = np.arange(len(rows))
    vals = [r["delta_score"] * 100.0 for r in rows]
    lo = [r["delta_score"] * 100.0 - r["delta_ci95"][0] * 100.0 for r in rows]
    hi = [r["delta_ci95"][1] * 100.0 - r["delta_score"] * 100.0 for r in rows]
    cols = [C_BLUE if v >= 0 else C_CORAL for v in vals]

    ax1.grid(axis="x", linestyle="--", linewidth=0.45, color=C_RULE, zorder=0)
    ax1.axvline(0.0, color=C_INK, lw=0.75, zorder=2)
    ax1.barh(y, vals, height=0.60, color=cols, alpha=0.90, zorder=3)
    ax1.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor=C_INK, elinewidth=0.85, capsize=1.9, capthick=0.75, zorder=4)

    for i, (v, r) in enumerate(zip(vals, rows)):
        if v >= 0:
            ax1.text(r["delta_ci95"][1] * 100.0 + 0.8, i, f"{v:+.1f}", va="center", ha="left", fontsize=6.9, color=C_INK)
        else:
            ax1.text(r["delta_ci95"][0] * 100.0 - 0.8, i, f"{v:+.1f}", va="center", ha="right",
                     fontsize=6.9, color=C_CORAL_INK, fontweight="bold")
        place_yaxis_icon(ax1, r["base_model"], i, x_axes=-0.055, size_pt=7.6)

    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_NAME.get(r["base_model"], r["base_model"]) for r in rows], fontsize=7.2)
    ax1.tick_params(axis="y", length=0, pad=13)
    ax1.invert_yaxis()
    ax1.set_xlim(-23.5, 21.5)
    ps.clean_ticks(ax1, axis="x", step=10)
    ax1.set_xlabel("Paired Agent − No-Tool (pp)", fontsize=7.6, labelpad=3)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel (b): Pooled 10-pair regime shifts
    pd_sum = vd["paired_delta"]["summary"]
    reg_labels = ["All\n(9c)", "Local\n(4t)", "Global\n(9t)", "3D\n(7t)"]
    reg_vals = [
        pd_sum["mean_delta_score"] * 100.0,
        pd_sum["mean_delta_local"] * 100.0,
        pd_sum["mean_delta_global"] * 100.0,
        pd_sum["mean_delta_macro_3d_7"] * 100.0,
    ]
    reg_cis = [
        pd_sum["mean_delta_ci95"],
        pd_sum["mean_delta_local_ci95"],
        pd_sum["mean_delta_global_ci95"],
        pd_sum["mean_delta_macro_3d_7_ci95"],
    ]
    reg_lo = [v - c[0] * 100.0 for v, c in zip(reg_vals, reg_cis)]
    reg_hi = [c[1] * 100.0 - v for v, c in zip(reg_vals, reg_cis)]
    reg_cols = [C_BLUE, C_MINT, C_GREY, C_BUTTER]

    x2 = np.arange(len(reg_labels))
    ax2.grid(axis="y", linestyle="--", linewidth=0.45, color=C_RULE, zorder=0)
    ax2.axhline(0.0, color=C_INK, lw=0.75, zorder=2)
    ax2.bar(x2, reg_vals, width=0.56, color=reg_cols, alpha=0.92, zorder=3)
    ax2.errorbar(x2, reg_vals, yerr=[reg_lo, reg_hi], fmt="none", ecolor=C_INK, elinewidth=0.9, capsize=2.2, capthick=0.75, zorder=4)
    for i, (v, c) in enumerate(zip(reg_vals, reg_cis)):
        top = c[1] * 100.0
        sig = "" if c[0] > 0 else "\n(n.s.)"
        ax2.text(i, top + 0.55, f"{v:+.2f}{sig}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold" if c[0] > 0 else "normal",
                 color=C_INK if c[0] > 0 else C_MUTED)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(reg_labels, fontsize=6.9)
    ax2.set_ylim(-2.2, 17.8)
    ps.clean_ticks(ax2, axis="y", step=5)
    ax2.set_ylabel("Mean Shift (pp)", fontsize=7.6, labelpad=2)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel (c): Exact 539-target Astra waterfall loaded directly from v7_stats.json (zero hardcoded numbers!)
    wf = v7["astra_waterfall"]
    cnt = wf["counts"]
    dlt = wf["deltas_pp"]
    a0 = wf["a0"]
    a1 = wf["a1"]
    d_ref, d_miss, d_to, d_err, d_gain = dlt["safety"], dlt["missing_output"], dlt["timeout"], dlt["api_error"], dlt["parseable"]
    sol_a1 = next(r["pass_at_1"]["score"] * 100.0 for r in vd["scoreboard_rows"] if r["model"] == "harbor:gpt-6.2-sol")
    non_ref = next(r["harbor_stats"]["non_refused_score"] * 100.0 for r in vd["scoreboard_rows"] if r["model"] == "harbor:gpt-6.3-astra_3600s")

    steps = [
        "No-\nTool",
        f"Safety\n({cnt['safety']})",
        f"No-Out\n({cnt['missing_output']})",
        f"Time-\nout ({cnt['timeout']})",
        f"Err.\n({cnt['api_error']})",
        f"Parse\n({cnt['parseable']})",
        "Agent",
    ]
    c1 = a0 + d_ref
    c2 = c1 + d_miss
    c3 = c2 + d_to
    c4 = c3 + d_err
    bottoms = [0.0, c1, c2, c3, c4, c4, 0.0]
    heights = [a0, -d_ref, -d_miss, -d_to, abs(d_err), d_gain, a1]
    wcols = [C_BLUE, C_CORAL, C_CORAL_EDGE, C_BUTTER, C_GREY, C_MINT, C_BLUE_INK]

    x3 = np.arange(len(steps))
    ax3.grid(axis="y", linestyle="--", linewidth=0.45, color=C_RULE, zorder=0)
    for i in range(len(steps)):
        if heights[i] > 0.0:
            ax3.bar(x3[i], heights[i], bottom=bottoms[i], width=0.58, color=wcols[i], alpha=0.92, zorder=3)
        else:
            # Genuine zero-position tick marker (never an artificial minimum-height bar!)
            ax3.plot([x3[i] - 0.29, x3[i] + 0.29], [bottoms[i], bottoms[i]], color=C_GREY_INK, lw=1.6, zorder=4)
    cum = [a0, c1, c2, c3, c4, a1]
    for i in range(5):
        ax3.plot([x3[i] + 0.29, x3[i + 1] - 0.29], [cum[i], cum[i]], color=C_MUTED, lw=0.6, ls=":", zorder=2)
    ax3.plot([x3[5] + 0.29, x3[6] - 0.29], [a1, a1], color=C_MUTED, lw=0.6, ls=":", zorder=2)

    ax3.axhline(sol_a1, color=C_BUTTER, lw=0.9, ls="--", zorder=4)
    ax3.text(6.38, sol_a1 + 0.5, f"Sol Agent {sol_a1:.1f}%", ha="right", va="bottom", fontsize=6.4, color=C_BUTTER_INK, fontweight="bold")
    ax3.axhline(non_ref, color=C_MINT, lw=0.85, ls="-.", zorder=4)
    ax3.text(6.38, non_ref + 0.5, f"Astra non-ref. (457) {non_ref:.1f}%", ha="right", va="bottom", fontsize=6.1, color=C_MINT_INK)

    ann = [
        (0, a0 + 0.9, f"{a0:.1f}", C_INK, "bottom"),
        (1, c1 - 0.9, f"{d_ref:.1f}", C_CORAL_INK, "top"),
        (2, c2 - 0.9, f"{d_miss:.1f}", C_CORAL_INK, "top"),
        (3, c3 - 0.9, f"{d_to:.1f}", C_BUTTER_INK, "top"),
        (4, c4 - 0.9, f"{d_err:.1f}", C_GREY_INK, "top"),
        (5, a1 + 0.9, f"+{d_gain:.1f}", C_MINT_INK, "bottom"),
        (6, a1 + 0.9, f"{a1:.1f}", C_BLUE_INK, "bottom"),
    ]
    for xi, yi, txt, col, va in ann:
        ax3.text(xi, yi, txt, ha="center", va=va, fontsize=6.5, fontweight="bold", color=col)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(steps, fontsize=6.9)
    ax3.set_ylim(0, 52.8)
    ps.clean_ticks(ax3, axis="y", step=10)
    ax3.set_ylabel("BDFE-Score (%)", fontsize=7.6, labelpad=2)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    n_total_wf = sum(cnt.values())
    add_subcap(fig, 0.268, 0.014, "(a)", "Per-Model Agent Shift", fontsize=8.3)
    add_subcap(fig, 0.538, 0.014, "(b)", "Pooled Regime Shifts", fontsize=8.3)
    add_subcap(fig, 0.840, 0.014, "(c)", f"Astra {n_total_wf}-Target Accounting", fontsize=8.3)
    save_exact(fig, "fig3_agentic_forensics")


# ==============================================================================
# FIGURE 4: Real 3D Structural Gallery (STIX Serif + rwrite Palette, White Canvas)
# ==============================================================================
def make_fig4(bundle):
    fig = plt.figure(figsize=(6.75, 3.78), facecolor="white")
    cases = bundle["cases"]

    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")
    bg.plot([0.445, 0.445], [0.025, 0.985], color=C_RULE, lw=0.75, zorder=1)
    bg.plot([0.005, 0.995], [0.500, 0.500], color=C_RULE, lw=0.75, zorder=1)

    # Panel (a): M4_001 RDKit side-by-side (resample=False keeps full 1500x900 native PPI in PDF!)
    img_a = render_rdkit_png(cases["M4_001"]["astra_smiles"], width=1500, height=900)
    img_d = render_rdkit_png(cases["M4_001"]["diffsbdd_smiles"], width=1500, height=900)

    ax_a1 = fig.add_axes([0.008, 0.625, 0.210, 0.345])
    ax_a1.imshow(img_a, interpolation="none", resample=False); ax_a1.axis("off")
    bg.text(0.113, 0.610, "Astra · PASS", fontsize=7.5, fontweight="bold", color=C_MINT_INK, ha="center", va="center")
    bg.text(0.113, 0.575, "6/6 pharm. (≤1.0Å) · 0 clash", fontsize=6.6, color=C_MUTED, ha="center", va="center")

    ax_a2 = fig.add_axes([0.226, 0.625, 0.210, 0.345])
    ax_a2.imshow(img_d, interpolation="none", resample=False); ax_a2.axis("off")
    bg.text(0.331, 0.610, "DiffSBDD · FAIL", fontsize=7.5, fontweight="bold", color=C_CORAL_INK, ha="center", va="center")
    bg.text(0.331, 0.575, "4/6 pharm. · QED 0.82", fontsize=6.6, color=C_MUTED, ha="center", va="center")
    bg.plot([0.222, 0.222], [0.570, 0.955], color=C_HAIRLINE, lw=0.65, ls=":", zorder=2)

    add_subcap(fig, 0.222, 0.514, "(a)", "Pharmacophore Interface Gap (M4)", fontsize=8.2)

    # Panel (b): Real M5_001 3-Helix Bundle + 5-Fold-Class Bar Chart
    ax_b3d = fig.add_axes([0.456, 0.620, 0.145, 0.355])
    cmap_m5 = LinearSegmentedColormap.from_list("m5", [C_BLUE_INK, C_BLUE, C_MINT])
    draw_3d_ribbon(ax_b3d, cases["M5_001"]["astra_ca"], lw_base=2.8, elev=16, azim=28, roll=12, pad=0.08, gradient_cmap=cmap_m5)
    bg.text(0.528, 0.606, "M5_001 Astra (3H)", fontsize=6.9, fontweight="bold", color=C_BLUE_INK, ha="center", va="center")
    bg.text(0.528, 0.575, "0.60Å scRMSD · PASS", fontsize=6.5, color=C_MINT_INK, ha="center", va="center")

    ax_bbar = fig.add_axes([0.654, 0.618, 0.336, 0.285])
    fc_short = ["α 3H", "α 4H", "β Sand", "α/β Fer", "α+β SH3"]
    fc_keys = ["all_alpha_3helix", "all_alpha_4helix", "all_beta_sandwich", "alpha_beta_ferredoxin", "alpha_plus_beta_sh3"]
    m5_fc = bundle["m5_fold_classes"]
    series = [
        ("Astra A0", C_BLUE,   [next(x["p1"] for x in m5_fc["Astra A0"] if x["fold_class"] == k) for k in fc_keys]),
        ("Astra A1", C_MINT,   [next(x["p1"] for x in m5_fc["Astra A1"] if x["fold_class"] == k) for k in fc_keys]),
        ("Sol A1",   C_BUTTER, [next(x["p1"] for x in m5_fc["Sol A1"]   if x["fold_class"] == k) for k in fc_keys]),
        ("RFdiff.",  C_GREY,   [next(x["p1"] for x in m5_fc["RFdiffusion"] if x["fold_class"] == k) for k in fc_keys]),
    ]
    xb = np.arange(len(fc_short))
    wb = 0.19
    ax_bbar.grid(axis="y", linestyle="--", lw=0.45, color=C_RULE, zorder=0)
    for si, (slab, scol, svals) in enumerate(series):
        ax_bbar.bar(xb + (si - 1.5) * wb, svals, width=wb, color=scol, alpha=0.92, label=slab, zorder=3)

    fer_gain = series[1][2][3] - series[0][2][3]
    ax_bbar.annotate(f"+{fer_gain:.0f} pp", xy=(3 - 0.5 * wb, series[1][2][3]), xytext=(3 - 0.5 * wb, series[1][2][3] + 7),
                     ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_MINT_INK, zorder=7)
    ax_bbar.text(2.0, 22, "Sol A1: 0%\nall β folds", ha="center", va="bottom", fontsize=6.4,
                 color=C_BUTTER_INK, fontweight="bold")

    ax_bbar.set_xticks(xb)
    ax_bbar.set_xticklabels(fc_short, fontsize=6.8)
    ax_bbar.set_ylim(0, 114)
    ps.clean_ticks(ax_bbar, axis="y", step=50)
    ax_bbar.tick_params(axis="y", labelsize=7.0, pad=1.5)
    ax_bbar.set_ylabel("M5 Pass@1 (%)", fontsize=7.3, labelpad=1.5)
    ax_bbar.spines["top"].set_visible(False); ax_bbar.spines["right"].set_visible(False)
    ax_bbar.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=4, frameon=False,
                   fontsize=6.7, handlelength=0.9, columnspacing=0.6, handletextpad=0.3)

    add_subcap(fig, 0.722, 0.514, "(b)", "Fold-Class Sensitivity & Agent Gain (M5)", fontsize=8.2)

    # Panel (c): Real M6_001 Context+Loop & Real M7_001 Motif+Scaffold
    c_ctx = cases["M6_001"]["context_ca"]
    r_ctx = cases["M6_001"]["context_res"]
    c_lp = cases["M6_001"]["loop_ca"]
    b_start = cases["M6_001"]["bridge_start"]
    left_pts = [p for p, r in zip(c_ctx, r_ctx) if r < b_start]
    right_pts = [p for p, r in zip(c_ctx, r_ctx) if r >= b_start]
    m6_all = left_pts + c_lp + right_pts
    m6_hi = [False] * len(left_pts) + [True] * len(c_lp) + [False] * len(right_pts)

    ax_c1 = fig.add_axes([0.008, 0.130, 0.210, 0.348])
    draw_3d_ribbon(ax_c1, m6_all, base_color=C_RIBBON_BASE, highlight_mask=m6_hi, highlight_color=C_CORAL,
                   lw_base=2.2, elev=24, azim=42, roll=10, pad=0.08)
    bg.text(0.113, 0.112, "M6_001 · Local vs. Context", fontsize=7.0, fontweight="bold", color=C_CORAL_INK, ha="center", va="center")
    bg.text(0.113, 0.081, "Self 1.46Å → Context 6.36Å", fontsize=6.4, color=C_MUTED, ha="center", va="center")

    m7_scaf = cases["M7_001"]["scaffold_ca"]
    m7_place = set(cases["M7_001"]["motif_placement"])
    m7_hi = np.array([(i + 1) in m7_place for i in range(len(m7_scaf))], dtype=bool)

    ax_c2 = fig.add_axes([0.226, 0.130, 0.210, 0.348])
    draw_3d_ribbon(ax_c2, m7_scaf, base_color=C_RIBBON_BASE, highlight_mask=m7_hi, highlight_color=C_CORAL,
                   lw_base=2.3, elev=20, azim=-35, roll=15, draw_spheres_mask=m7_hi, sphere_color=C_CORAL, pad=0.10)
    bg.text(0.331, 0.112, "M7_001 · Motif vs. Global", fontsize=7.0, fontweight="bold", color=C_CORAL_INK, ha="center", va="center")
    bg.text(0.331, 0.081, "Motif 0.65Å → Global TM 0.33", fontsize=6.4, color=C_MUTED, ha="center", va="center")
    bg.plot([0.222, 0.222], [0.075, 0.468], color=C_HAIRLINE, lw=0.65, ls=":", zorder=2)

    add_subcap(fig, 0.222, 0.013, "(c)", "Local Closure vs. Global Misfold (M6, M7)", fontsize=8.0)

    # Panel (d): Real M9_034 RNA Junction + Stem-Count Drop
    ax_d1 = fig.add_axes([0.460, 0.285, 0.132, 0.195])
    cmap_od = LinearSegmentedColormap.from_list("od", [C_MINT_INK, C_MINT, C_TEAL])
    draw_3d_ribbon(ax_d1, cases["M9_034"]["odesign_c4"], lw_base=2.5, elev=22, azim=30, pad=0.10, gradient_cmap=cmap_od)
    bg.text(0.526, 0.272, "ODesign · 1.62Å PASS", fontsize=6.7, fontweight="bold", color=C_MINT_INK, ha="center", va="center")

    ax_d2 = fig.add_axes([0.460, 0.095, 0.132, 0.165])
    cmap_af = LinearSegmentedColormap.from_list("af", [C_CORAL_INK, C_CORAL, C_CORAL_EDGE])
    draw_3d_ribbon(ax_d2, cases["M9_034"]["astra_c4"], lw_base=2.5, elev=22, azim=30, pad=0.10, gradient_cmap=cmap_af)
    bg.text(0.526, 0.081, "Astra · 17.94Å FAIL", fontsize=6.7, fontweight="bold", color=C_CORAL_INK, ha="center", va="center")

    ax_dcur = fig.add_axes([0.654, 0.130, 0.336, 0.275])
    st = bundle["m9_stem_stats"]
    x_st = np.array([0, 1, 2])
    y_od = [st["ODesign"]["1"]["pct"], st["ODesign"]["2"]["pct"], st["ODesign"][">=3"]["pct"]]
    y_as = [st["Astra A0"]["1"]["pct"], st["Astra A0"]["2"]["pct"], st["Astra A0"][">=3"]["pct"]]
    y_so = [st["Sol A1"]["1"]["pct"], st["Sol A1"]["2"]["pct"], st["Sol A1"][">=3"]["pct"]]

    ax_dcur.grid(True, linestyle="--", lw=0.45, color=C_RULE, zorder=0)
    ax_dcur.plot(x_st, y_od, "-o", color=C_MINT,   lw=2.0, markersize=4.4, label="ODesign (Spec.)", zorder=4)
    # Clear horizontal separation (±0.072) at >=3 stems so Astra square & Sol hollow triangle never touch!
    ax_dcur.plot(x_st - np.array([0.0, 0.0, 0.072]), y_as, "-s", color=C_BLUE, lw=2.0, markersize=4.2, label="Astra A0", zorder=4)
    ax_dcur.plot(x_st + np.array([0.0, 0.0, 0.072]), y_so, "--^", color=C_BUTTER, lw=1.4, markersize=4.3,
                 markerfacecolor=C_WHITE, markeredgewidth=1.3, label="Sol A1", zorder=5)

    # Shift right endpoint labels slightly right (x=2.19) so Sol triangle clears 'S' cleanly!
    ax_dcur.text(2.19, y_od[2], f"{y_od[2]:.1f}%", fontsize=6.9, fontweight="bold", color=C_MINT_INK, va="center", ha="left")
    ax_dcur.text(2.19, y_as[2] + 5.5, f"Astra {y_as[2]:.1f}%", fontsize=6.4, fontweight="bold", color=C_BLUE_INK, va="center", ha="left")
    ax_dcur.text(2.19, y_so[2] - 6.5, f"Sol {y_so[2]:.1f}%", fontsize=6.3, fontweight="bold", color=C_BUTTER_INK, va="center", ha="left")
    # Place 95% cleanly above green and 85% cleanly in left margin so ZERO line intersections!
    ax_dcur.text(0.06, y_od[0] + 6.5, f"{y_od[0]:.0f}%", fontsize=6.6, color=C_MINT_INK, fontweight="bold", ha="left")
    ax_dcur.text(-0.07, y_as[0], f"{y_as[0]:.0f}%", fontsize=6.5, color=C_BLUE_INK, fontweight="bold", va="center", ha="right")

    ax_dcur.text(0.55, 19.0, "Multi-contact (n=8):\nODesign 5/8 vs. Astra 0/8",
                 ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_PLUM_INK)

    ax_dcur.set_xticks(x_st)
    ax_dcur.set_xticklabels(["1 stem", "2 stems", "≥3 stems"], fontsize=7.1)
    ax_dcur.set_xlim(-0.38, 2.84)
    ax_dcur.set_ylim(0, 112)
    ps.clean_ticks(ax_dcur, axis="y", step=50)
    ax_dcur.tick_params(axis="y", labelsize=7.0, pad=1.5)
    ax_dcur.set_ylabel("Refold After Gates (%)", fontsize=7.3, labelpad=1.5)
    ax_dcur.spines["top"].set_visible(False); ax_dcur.spines["right"].set_visible(False)
    ax_dcur.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=3, frameon=False,
                   fontsize=6.7, handlelength=1.1, columnspacing=0.6, handletextpad=0.3)

    add_subcap(fig, 0.722, 0.013, "(d)", "RNA Stem-Complexity Drop (M9)", fontsize=8.2)
    save_exact(fig, "fig4_3d_showcase")


# ==============================================================================
# FIGURE 5: Side-Chain Leakage Dumbbell (with Provider Icons!) + Triplets
# ==============================================================================
def make_fig5(vd):
    fig = plt.figure(figsize=(6.75, 2.42), facecolor="white")
    ax1 = fig.add_axes([0.160, 0.245, 0.408, 0.635])
    ax2 = fig.add_axes([0.648, 0.245, 0.344, 0.635])

    m1_order = [
        "aihub:gpt-6.3-astra",
        "aihub:gpt-6.2-sol",
        "litellm:hy4",
        "litellm:minimax-m4",
        "litellm:deepseek-v4.1-flash",
        "aihub:glm-5.4",
        "litellm:kimi-k3.1-pro",
        "litellm:claude-opus-5.5",
        "litellm:qwen4-max",
        "litellm:deepseek-v4-pro",
    ]
    y = np.arange(len(m1_order))
    ax1.grid(axis="x", linestyle="--", lw=0.45, color=C_RULE, zorder=0)
    # Keep heterogeneous Pass@1 mismatched-twin control cleanly OFF the native-recovery axis!
    ax1.text(79.5, 9.25, "Mismatched twins: 0% Pass@1 (all 10)", ha="right", va="bottom",
             fontsize=6.4, style="italic", color=C_MUTED, zorder=7)

    for i, mid in enumerate(m1_order):
        ab = vd["per_model_groups"][mid]["m1_ablation"]
        v_main = ab["main"]["mean_native_recovery"] * 100.0
        v_t2f  = ab["arm2_trace2fold"]["mean_native_recovery"] * 100.0
        v_sc   = ab["arm3_true_sidechain"]["mean_native_recovery"] * 100.0
        bk = mid.split(":", 1)[1]

        up = v_sc >= v_main
        # Keep True Side-Chain coral on ALL 10 rows (dashed grey connector on declining rows -> zero undocumented colors!)
        ax1.plot([v_main, v_sc], [i, i], color=C_CORAL if up else C_GREY,
                 ls="-" if up else "--", lw=1.6, alpha=0.88, zorder=2)
        # Generous 3-way vertical dodge (±0.28) whenever any pair of markers falls within 6.0 pp horizontally (ZERO occlusion even at 8x zoom!)
        dy_m, dy_t, dy_s = 0.0, 0.0, 0.0
        close_mt = abs(v_main - v_t2f) < 6.0
        close_ts = abs(v_t2f - v_sc) < 6.0
        close_ms = abs(v_main - v_sc) < 6.0
        if close_mt and close_ts:
            dy_m, dy_t, dy_s = -0.28, +0.28, 0.0
        elif close_mt:
            dy_m, dy_t = -0.26, +0.26
        elif close_ts:
            dy_t, dy_s = +0.26, -0.24
        elif close_ms:
            dy_m, dy_s = -0.26, +0.26
        ax1.scatter([v_main], [i + dy_m], s=18, color=C_BLUE, edgecolor=C_WHITE, lw=0.45, zorder=5,
                    label="Backbone Only" if i == 0 else None)
        ax1.scatter([v_t2f],  [i + dy_t], s=17, marker="D", color=C_BUTTER, edgecolor=C_WHITE, lw=0.45, zorder=6,
                    label="Virtual Cβ" if i == 0 else None)
        ax1.scatter([v_sc],   [i + dy_s], s=21, color=C_CORAL, edgecolor=C_WHITE, lw=0.45, zorder=7,
                    label="Exp. centroid dir." if i == 0 else None)

        ratio = v_sc / max(v_main, 0.1)
        if up:
            ax1.text(max(v_sc, v_main) + 1.6, i, f"{v_sc:.1f}% ({ratio:.1f}×)",
                     va="center", ha="left", fontsize=6.7, fontweight="bold" if i < 3 else "normal", color=C_CORAL_INK)
        else:
            ax1.text(max(v_sc, v_main) + 1.6, i, f"{v_sc:.1f}% (↓)",
                     va="center", ha="left", fontsize=6.6, color=C_MUTED)
        place_yaxis_icon(ax1, bk, i, x_axes=-0.032, size_pt=7.6)

    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_NAME.get(m.split(":", 1)[1], m) for m in m1_order], fontsize=7.2)
    ax1.tick_params(axis="y", length=0, pad=13)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 81)
    ps.clean_ticks(ax1, axis="x", step=20)
    ax1.set_xlabel("Native Sequence Recovery (%, n = 25)", fontsize=7.7, labelpad=3)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.56, 1.18), ncol=3, frameon=False,
               fontsize=6.9, handletextpad=0.22, columnspacing=0.55)

    # Panel (b): Compositionality Triplets (Astra) — conditional counts loaded dynamically from verified_data.json!
    ct = vd["per_model_groups"]["aihub:gpt-6.3-astra"]["compositionality_tables"]
    comp_meta = [("M8b", "Frag. Link"), ("M6", "Prot. Loop"), ("M10", "RNA Motif"), ("M7", "Prot. Motif")]
    comp_tasks = []
    for tk, lbl in comp_meta:
        tt = ct[tk]["truth_table_8row"]
        comp_tasks.append((tk, f"{lbl}\n({tt['I1_G1_J1']}/{tt['I1_G1_J0'] + tt['I1_G1_J1']})"))
    x2 = np.arange(len(comp_tasks))
    w2 = 0.24
    ax2.grid(axis="y", linestyle="--", lw=0.45, color=C_RULE, zorder=0)

    i_vals = [ct[tk]["pass_I"] * 100.0 for tk, _ in comp_tasks]
    g_vals = [ct[tk]["pass_G"] * 100.0 for tk, _ in comp_tasks]
    j_vals = [ct[tk]["pass_J"] * 100.0 for tk, _ in comp_tasks]

    ax2.bar(x2 - w2, i_vals, width=w2, color=C_BUTTER, alpha=0.92, label="Identity", zorder=3)
    ax2.bar(x2,      g_vals, width=w2, color=C_MINT,   alpha=0.92, label="Geometry", zorder=3)
    ax2.bar(x2 + w2, j_vals, width=w2, color=C_BLUE,   alpha=0.96, label="Joint", zorder=3)

    for idx in range(len(comp_tasks)):
        if idx == 0:
            ax2.text(x2[idx], 103.5, "100 (all 3)", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color=C_BLUE_INK)
        else:
            for dx, v, col in [(-w2, i_vals[idx], C_BUTTER_INK), (0.0, g_vals[idx], C_MINT_INK), (w2, j_vals[idx], C_BLUE_INK)]:
                ax2.text(x2[idx] + dx, v + 2.2, f"{v:.0f}", ha="center", va="bottom",
                         fontsize=6.9, fontweight="bold" if dx > 0 else "normal", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lab for _, lab in comp_tasks], fontsize=7.0)
    ax2.set_ylim(0, 122)
    ps.clean_ticks(ax2, axis="y", step=25)
    ax2.set_ylabel("Strict Pass@1 (%)", fontsize=7.7, labelpad=2)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=3, frameon=False,
               fontsize=7.0, handlelength=0.85, columnspacing=0.65, handletextpad=0.3)

    add_subcap(fig, 0.362, 0.014, "(a)", "Side-Chain Leakage (10 Models)", fontsize=8.3)
    add_subcap(fig, 0.820, 0.014, "(b)", "Component vs. Joint Retention", fontsize=8.3)
    save_exact(fig, "fig5_probes")


# ==============================================================================
# FIGURE 6 (Appendix): 10-Model Harbor Execution — ZERO TOP TITLE + Provider Icons!
# ==============================================================================
def make_fig6_harbor(vd):
    fig = plt.figure(figsize=(6.75, 2.38), facecolor="white")
    ax = fig.add_axes([0.198, 0.178, 0.642, 0.705])

    a0_official_bases = {
        r["model"].split(":", 1)[1]
        for r in vd["scoreboard_rows"]
        if r["track"] == "Track A0 (Zero-Tool)" and r["status"] == "official"
    }
    a1_rows = [
        r for r in vd["scoreboard_rows"]
        if r["track"] == "Track A1 (Harbor)" and r["status"] == "official"
        and r["model"].replace("harbor:", "").replace("_3600s", "") in a0_official_bases
    ]
    a1_rows.sort(key=lambda r: r["pass_at_1"]["score"], reverse=True)

    # Verified terminal provider-evidence breakdown (reclassified from /data/bdfe_harbor_jobs_v2 result.json!)
    EXPLICIT_SAFETY = {"gpt-6.3-astra": 82, "gpt-6.2-sol": 7, "claude-opus-5.5": 132}
    API_FORMAT_ERR  = {"kimi-k3.1-pro": 33, "claude-opus-5.5": 147}

    m_names, base_keys = [], []
    p_pass, p_pfail, p_miss, p_ref, p_apierr, p_to, strict_scores = [], [], [], [], [], [], []
    for r in a1_rows:
        mid = r["model"]
        bk = mid.replace("harbor:", "").replace("_3600s", "")
        base_keys.append(bk)
        m_names.append(DISPLAY_NAME.get(bk, bk))
        hs = r["harbor_stats"]
        n_tot = hs["n_trials"]
        n_parse = hs["parseable"]; n_to = hs["timeouts"]; n_miss = hs["missing_output"]
        n_ref = EXPLICIT_SAFETY.get(bk, 0)
        n_aerr = API_FORMAT_ERR.get(bk, 0)
        gs = vd["per_model_groups"][mid]["groups"]
        n_pass = sum(round((gs.get(f"{tk}:main", {}).get("pass_at_1") or 0.0) * (gs.get(f"{tk}:main", {}).get("n_targets") or 0))
                     for tk in ["M1","M2","M3","M4","M5","M6","M9","M7","M8a","M8c","M10","M8b","M11"])
        n_pfail = max(0, n_parse - n_pass)
        n_other = max(0, n_tot - n_pass - n_pfail - n_miss - n_ref - n_aerr - n_to)
        p_pass.append(100.0 * n_pass / n_tot)
        p_pfail.append(100.0 * n_pfail / n_tot)
        p_miss.append(100.0 * n_miss / n_tot)
        p_ref.append(100.0 * n_ref / n_tot)
        p_apierr.append(100.0 * (n_aerr + n_other) / n_tot)
        p_to.append(100.0 * n_to / n_tot)
        strict_scores.append(r["pass_at_1"]["score"] * 100.0)

    y = np.arange(len(a1_rows))
    p_pass, p_pfail, p_miss, p_ref, p_apierr, p_to = map(np.array, (p_pass, p_pfail, p_miss, p_ref, p_apierr, p_to))
    h = 0.64
    ax.grid(False)
    ax.barh(y, p_pass, height=h, color=C_BLUE, label="Pass")
    ax.barh(y, p_pfail, left=p_pass, height=h, color=C_BLUE_EDGE, label="Eval fail")
    ax.barh(y, p_miss, left=p_pass + p_pfail, height=h, color=C_GREY_EDGE, label="25-turn no JSON")
    ax.barh(y, p_ref, left=p_pass + p_pfail + p_miss, height=h, color=C_CORAL, label="Explicit refusal")
    ax.barh(y, p_apierr, left=p_pass + p_pfail + p_miss + p_ref, height=h, color=C_PLUM, label="Invalid/format err.")
    ax.barh(y, p_to, left=p_pass + p_pfail + p_miss + p_ref + p_apierr, height=h, color=C_BUTTER, label="Timeout")

    ax.text(102.0, -0.92, "BDFE@1 (Saf.)", ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=C_MUTED, clip_on=False)
    for i, (r, bk) in enumerate(zip(a1_rows, base_keys)):
        nr = EXPLICIT_SAFETY.get(bk, 0)
        tag = f"{strict_scores[i]:5.2f}% ({nr} saf.)" if nr > 0 else f"{strict_scores[i]:5.2f}%"
        ax.text(102.0, i, tag, va="center", ha="left", fontsize=7.0,
                color=C_CORAL_INK if nr >= 20 else C_INK, fontweight="bold" if nr >= 20 else "normal",
                clip_on=False)
        place_yaxis_icon(ax, bk, i, x_axes=-0.020, size_pt=7.8)

    ax.set_yticks(y); ax.set_yticklabels(m_names, fontsize=7.5)
    ax.tick_params(axis="y", length=0, pad=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ps.clean_ticks(ax, axis="x", step=25)
    ax.set_xlabel("Share of 539 Coding-Agent Trials (%)", fontsize=7.9, labelpad=3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.16), ncol=6, frameon=False,
              fontsize=6.6, handlelength=0.85, columnspacing=0.55, handletextpad=0.28)

    save_exact(fig, "fig_app_harbor")


# ==============================================================================
# FIGURE 7 (Appendix): Entity Decomposition + Matched 48-Target Track AT Control
# ==============================================================================
def make_fig_app_contrib(v4, at):
    fig = plt.figure(figsize=(6.75, 2.48), facecolor="white")
    ax1 = fig.add_axes([0.075, 0.245, 0.410, 0.655])
    ax2 = fig.add_axes([0.575, 0.245, 0.415, 0.655])

    mc = v4["molecule_class_contributions"]
    cls = mc["classes"]
    all9 = mc["total_bdfe_delta_pp"]
    excl_mol = (cls["Protein"]["bdfe_weighted_contrib_pp"] + cls["DNA"]["bdfe_weighted_contrib_pp"] + cls["RNA"]["bdfe_weighted_contrib_pp"]) * (9.0 / 7.0)
    cats = ["Small\nMol.", "Protein", "DNA", "RNA", "All 9\nCells", "Recomp.\n7-Cell"]
    vals = [
        cls["SmallMol"]["bdfe_weighted_contrib_pp"],
        cls["Protein"]["bdfe_weighted_contrib_pp"],
        cls["DNA"]["bdfe_weighted_contrib_pp"],
        cls["RNA"]["bdfe_weighted_contrib_pp"],
        all9,
        excl_mol,
    ]
    cols = [C_MINT, C_BLUE, C_CORAL, C_CORAL, C_BLUE_INK, C_GREY]
    x = np.arange(len(cats))
    ax1.grid(axis="y", linestyle="--", lw=0.45, color=C_RULE, zorder=0)
    ax1.axhline(0, color=C_INK, lw=0.75, zorder=2)
    ax1.axvline(3.5, color=C_RULE, lw=0.8, ls="--", zorder=1)
    ax1.bar(x, vals, width=0.58, color=cols, alpha=0.92, zorder=3)
    for i, v in enumerate(vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.14 if v >= 0 else -0.15
        ax1.text(i, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=6.9,
                 fontweight="bold" if i in (0, 4, 5) else "normal",
                 color=C_MINT_INK if i == 0 else (C_CORAL_INK if v < 0 else C_INK))
    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=6.9)
    ax1.set_ylim(-1.15, 4.35)
    ps.clean_ticks(ax1, axis="y", step=1)
    ax1.set_ylabel("Contribution to Δ (pp)", fontsize=7.6, labelpad=2)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Read Track AT slices directly from track_at_results.json!
    as_sl = at["models"]["GPT-6.3 Astra"]["slices"]
    so_sl = at["models"]["GPT-6.2 Sol"]["slices"]
    groups = ["Astra\nAll (48)", "Astra\nFold (32)", "Sol\nAll (48)", "Sol\nFold (32)"]
    v_a0 = [as_sl["all_48"]["a0_pct"], as_sl["global_32"]["a0_pct"], so_sl["all_48"]["a0_pct"], so_sl["global_32"]["a0_pct"]]
    v_at = [as_sl["all_48"]["at_pct"], as_sl["global_32"]["at_pct"], so_sl["all_48"]["at_pct"], so_sl["global_32"]["at_pct"]]
    v_a1 = [as_sl["all_48"]["a1_pct"], as_sl["global_32"]["a1_pct"], so_sl["all_48"]["a1_pct"], so_sl["global_32"]["a1_pct"]]
    x2 = np.arange(len(groups))
    w = 0.24
    ax2.grid(axis="y", linestyle="--", lw=0.45, color=C_RULE, zorder=0)
    ax2.axvline(1.5, color=C_RULE, lw=0.8, ls="--", zorder=1)
    ax2.bar(x2 - w, v_a0, width=w, color=C_GREY, label="No-Tool (A0)", zorder=3)
    ax2.bar(x2,     v_at, width=w, color=C_MINT, label="Text Refine (AT)", zorder=3)
    ax2.bar(x2 + w, v_a1, width=w, color=C_BLUE, label="Coding Agent (A1)", zorder=3)
    for i in range(len(groups)):
        for dx, v, col in [(-w, v_a0[i], C_GREY_INK), (0, v_at[i], C_MINT_INK), (w, v_a1[i], C_BLUE_INK)]:
            ax2.text(x2[i] + dx, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4,
                     fontweight="bold" if (i == 0 and dx == 0) or (i == 2 and dx == w) else "normal", color=col)
    # Compute Track AT annotations dynamically from track_at_results.json (zero hardcoded strings!)
    as_at_ref = as_sl["all_48"]["at_safety_refusals"]
    as_a1_ref = as_sl["all_48"]["a1_safety_refusals"]
    sol_d_pp  = so_sl["all_48"]["delta_a1_minus_at_pp"]
    sol_p_val = so_sl["all_48"]["pairs_at_vs_a1"]["mcnemar_p"]
    ax2.annotate(f"{as_at_ref} vs {as_a1_ref}\nsafety ref.", xy=(0.0, v_at[0]), xytext=(0.45, 58.2),
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_MINT_INK)
    ax2.annotate(f"{sol_d_pp:+.1f} pp\n(p={sol_p_val:.3f})", xy=(2 + w, v_a1[2]), xytext=(2.25, 53.0),
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE_INK)

    n_at_tot = as_sl["all_48"]["n"]
    ax2.set_xticks(x2); ax2.set_xticklabels(groups, fontsize=7.0)
    ax2.set_ylim(0, 71)
    ps.clean_ticks(ax2, axis="y", step=20)
    ax2.set_ylabel(f"Matched {n_at_tot}-Target Pass@1 (%)", fontsize=7.6, labelpad=2)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.16), ncol=3, frameon=False,
               fontsize=6.9, handlelength=0.85, columnspacing=0.6, handletextpad=0.3)

    add_subcap(fig, 0.280, 0.014, "(a)", "Entity Share of Pooled Agent Gain", fontsize=8.3)
    add_subcap(fig, 0.782, 0.014, "(b)", f"{n_at_tot}-Target Three-Protocol Control", fontsize=8.3)
    save_exact(fig, "fig_app_contrib")


if __name__ == "__main__":
    vd = json.loads(VD_PATH.read_text())
    v4 = json.loads(V4_PATH.read_text())
    v7 = json.loads(V7_PATH.read_text())
    at = json.loads(AT_PATH.read_text())
    bundle = json.loads(BUNDLE_PATH.read_text())
    make_fig2(vd)
    make_fig3(vd, v7)
    make_fig4(bundle)
    make_fig5(vd)
    make_fig6_harbor(vd)
    make_fig_app_contrib(v4, at)

    for stem in ["fig1_hero", "fig2_landscape_tokens", "fig3_agentic_forensics",
                 "fig4_3d_showcase", "fig5_probes", "fig_app_harbor", "fig_app_contrib"]:
        p = OUT_DIR / f"{stem}.pdf"
        out = subprocess.check_output(["pdffonts", str(p)], text=True)
        sz = subprocess.check_output(["pdfinfo", str(p)], text=True)
        psz = [l for l in sz.splitlines() if "Page size:" in l][0]
        has_t3 = "Type 3" in out
        print(f"CHECK {stem}.pdf -> {psz} | Type3={has_t3}")
        assert not has_t3, f"Type 3 font detected in {stem}.pdf!"
    print("ALL 7 RWRITE FIGURES GENERATED & VERIFIED CLEAN!")
