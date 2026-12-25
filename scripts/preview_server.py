#!/usr/bin/env python3
"""GitHub-style interactive repository & README (EN/ZH) + live Multi-Track / Local->Global preview server.

Run:
    python3 scripts/preview_server.py --port 8936
"""

from __future__ import annotations

import argparse
import html
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "src" / "bdfe_open" / "resources" / "paper_summary.json"

IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".venv", ".git", "runs"}


def list_dir_entries(rel_path: str) -> list[dict]:
    target = (REPO_ROOT / rel_path).resolve()
    if not str(target).startswith(str(REPO_ROOT.resolve())) or not target.is_dir():
        return []
    dirs, files = [], []
    for p in sorted(target.iterdir(), key=lambda x: x.name.lower()):
        if p.name in IGNORE_NAMES or p.name.endswith(".pyc") or p.name.endswith(".egg-info"):
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        item = {
            "name": p.name,
            "path": rel,
            "is_dir": p.is_dir(),
            "size": p.stat().st_size if p.is_file() else 0,
        }
        (dirs if p.is_dir() else files).append(item)
    return dirs + files


def read_repo_file(rel_path: str) -> tuple[str, int]:
    target = (REPO_ROOT / rel_path).resolve()
    if not str(target).startswith(str(REPO_ROOT.resolve())) or not target.is_file():
        return "", 0
    size = target.stat().st_size
    if target.suffix in (".gz", ".png", ".jpg", ".pdf"):
        return f"[Binary file: {rel_path} ({size:,} bytes)]", size
    return target.read_text(encoding="utf-8", errors="replace"), size


def simple_md_to_html(md_text: str) -> str:
    """Clean, dependency-free GitHub-flavored Markdown renderer (tables, fenced code, images, badges, lists)."""
    lines = md_text.splitlines()
    out: list[str] = []
    in_code = False
    code_lang = ""
    code_buf: list[str] = []
    in_table = False
    table_buf: list[list[str]] = []
    in_ul = False

    def inline_fmt(s: str) -> str:
        # Preserve raw HTML tags like <div>, <p>, <img>, <em>, <b>, <br>
        if re.match(r"^\s*</?(?:div|p|img|br|em|b|strong|a|span)\b", s):
            return s
        # Images ![alt](src)
        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img alt="\1" src="\2" class="gh-badge"/>', s)
        # Links [text](href)
        def _lnk(m):
            lbl, href = m.group(1), m.group(2)
            if href.endswith(".md"):
                if href == "README.md":
                    return f'<a href="javascript:setLang(\'en\')">{lbl}</a>'
                if href == "README_ZH.md":
                    return f'<a href="javascript:setLang(\'zh\')">{lbl}</a>'
                return f'<a href="javascript:openFile(\'{href}\')">{lbl}</a>'
            return f'<a href="{href}">{lbl}</a>'
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _lnk, s)
        # Inline code
        s = re.sub(r"`([^`]+)`", lambda m: f"<code>{html.escape(m.group(1))}</code>", s)
        # Bold & italic
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        return s

    def flush_table():
        nonlocal in_table, table_buf
        if not in_table or not table_buf:
            return
        out.append('<div class="tbl-wrap"><table><thead><tr>')
        for cell in table_buf[0]:
            out.append(f"<th>{inline_fmt(cell)}</th>")
        out.append("</tr></thead><tbody>")
        for row in table_buf[2:]:
            out.append("<tr>" + "".join(f"<td>{inline_fmt(c)}</td>" for c in row) + "</tr>")
        out.append("</tbody></table></div>")
        in_table = False
        table_buf = []

    def flush_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    for line in lines:
        if line.strip().startswith("```"):
            flush_table(); flush_ul()
            if not in_code:
                in_code = True
                code_lang = line.strip()[3:].strip() or "text"
                code_buf = []
            else:
                code_escaped = html.escape("\n".join(code_buf))
                out.append(
                    f'<div class="code-box"><div class="code-hdr"><span>{html.escape(code_lang)}</span>'
                    f'<button onclick="copyCode(this)">Copy</button></div>'
                    f'<pre><code>{code_escaped}</code></pre></div>'
                )
                in_code = False
            continue
        if in_code:
            code_buf.append(line)
            continue

        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_ul()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            table_buf.append(cells)
            in_table = True
            continue
        else:
            flush_table()

        if not stripped:
            flush_ul()
            continue

        if stripped == "---":
            flush_ul()
            out.append("<hr/>")
            continue

        if re.match(r"^<(/|div|p|img|br|em)", stripped):
            flush_ul()
            out.append(line)
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            flush_ul()
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{inline_fmt(m_h.group(2))}</h{lvl}>")
            continue

        if stripped.startswith("> "):
            flush_ul()
            out.append(f"<blockquote>{inline_fmt(stripped[2:])}</blockquote>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_fmt(stripped[2:])}</li>")
            continue

        flush_ul()
        out.append(f"<p>{inline_fmt(stripped)}</p>")

    flush_table(); flush_ul()
    return "\n".join(out)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>bdfe-bench/bdfe-open · Biomolecular Design's First Exam</title>
<style>
  :root {
    --bg: #ffffff; --bg2: #f6f8fa; --border: #d0d7de; --border-lt: #e5eaf0;
    --ink: #1f2328; --muted: #656d76; --accent: #0969da;
    --mint: #1f7e5f; --mint-bg: #e7f6ef; --coral: #c95237; --coral-bg: #fdece8;
    --blue: #2864a8; --blue-bg: #eaf2fb;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif; color: var(--ink); background: var(--bg); line-height: 1.55; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  /* GitHub Top Bar */
  .gh-header { background: var(--bg2); border-bottom: 1px solid var(--border); padding: 14px 24px 0; }
  .gh-repo-row { max-width: 1240px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; padding-bottom: 12px; }
  .gh-title { display: flex; align-items: center; gap: 8px; font-size: 19px; }
  .gh-title .org { color: var(--accent); }
  .gh-title .repo { font-weight: 700; color: var(--accent); }
  .gh-pill { font-size: 12px; padding: 2px 8px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); background: #fff; font-weight: 500; }
  .gh-actions { display: flex; align-items: center; gap: 8px; }
  .btn { font-size: 12.5px; font-weight: 600; padding: 5px 12px; border-radius: 6px; border: 1px solid var(--border); background: #fff; color: var(--ink); cursor: pointer; display: inline-flex; align-items: center; gap: 5px; }
  .btn:hover { background: #f3f4f6; }
  .btn.primary { background: #1f883d; color: #fff; border-color: #1f883d; }
  .btn.primary:hover { background: #1a7f37; }
  .btn.lang-active { background: var(--blue-bg); border-color: var(--blue); color: var(--blue); }

  .gh-tabs { max-width: 1240px; margin: 0 auto; display: flex; gap: 4px; }
  .gh-tab { padding: 9px 14px; font-size: 14px; color: var(--ink); border-bottom: 2px solid transparent; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; font-weight: 500; }
  .gh-tab:hover { background: rgba(208,215,222,0.28); border-radius: 6px 6px 0 0; }
  .gh-tab.active { font-weight: 600; border-bottom-color: #fd8c73; }
  .cnt-badge { background: rgba(175,184,193,0.25); padding: 1px 7px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }

  /* Main Container */
  .wrap { max-width: 1240px; margin: 22px auto; padding: 0 24px 48px; }
  .code-layout { display: grid; grid-template-columns: minmax(0, 1fr) 290px; gap: 24px; align-items: start; }
  @media (max-width: 980px) { .code-layout { grid-template-columns: 1fr; } }

  /* File Tree Box */
  .gh-box { border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: #fff; margin-bottom: 20px; }
  .gh-box-hdr { background: var(--bg2); border-bottom: 1px solid var(--border); padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; font-size: 13px; }
  .crumbs { display: flex; align-items: center; gap: 4px; font-weight: 600; }
  .tree-row { display: grid; grid-template-columns: 24px 1fr 120px; align-items: center; padding: 7px 14px; border-top: 1px solid var(--border-lt); font-size: 13.5px; cursor: pointer; }
  .tree-row:first-child { border-top: none; }
  .tree-row:hover { background: var(--bg2); }
  .tree-size { text-align: right; color: var(--muted); font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  /* Code Viewer */
  .file-code { margin: 0; padding: 14px; overflow-x: auto; font-size: 12.5px; line-height: 1.5; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #fff; }
  .file-code .ln { display: inline-block; width: 42px; color: #8c959f; user-select: none; text-align: right; padding-right: 14px; }

  /* Markdown Body */
  .md-body { padding: 24px 32px; font-size: 14.5px; }
  .md-body h1 { font-size: 26px; border-bottom: 1px solid var(--border-lt); padding-bottom: 8px; margin-top: 4px; }
  .md-body h2 { font-size: 20px; border-bottom: 1px solid var(--border-lt); padding-bottom: 6px; margin-top: 26px; }
  .md-body h3 { font-size: 16px; margin-top: 18px; }
  .md-body img { max-width: 100%; height: auto; border-radius: 6px; }
  .md-body img.gh-badge { border-radius: 2px; vertical-align: middle; }
  .md-body code { background: rgba(175,184,193,0.22); padding: 2px 5px; border-radius: 4px; font-size: 86%; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .md-body blockquote { margin: 12px 0; padding: 6px 14px; color: var(--muted); border-left: 3.5px solid var(--border); background: var(--bg2); border-radius: 0 4px 4px 0; }
  .md-body hr { border: 0; border-top: 1px solid var(--border-lt); margin: 20px 0; }
  .code-box { border: 1px solid var(--border-lt); border-radius: 6px; overflow: hidden; margin: 12px 0; background: var(--bg2); }
  .code-hdr { display: flex; justify-content: space-between; align-items: center; padding: 4px 12px; font-size: 11.5px; color: var(--muted); border-bottom: 1px solid var(--border-lt); }
  .code-hdr button { font-size: 11px; padding: 2px 8px; border: 1px solid var(--border); border-radius: 4px; background: #fff; cursor: pointer; }
  .code-box pre { margin: 0; padding: 12px 14px; overflow-x: auto; font-size: 12.5px; line-height: 1.48; }
  .code-box pre code { background: none; padding: 0; font-size: 12.5px; }
  .tbl-wrap { overflow-x: auto; margin: 14px 0; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; }
  th { background: var(--bg2); font-weight: 600; }
  tr:nth-child(even) td { background: #fbfcfd; }

  /* Sidebar */
  .side-card { font-size: 13.5px; }
  .side-card h4 { margin: 0 0 8px; font-size: 14.5px; }
  .side-card p { color: var(--muted); margin: 0 0 12px; font-size: 13px; }
  .topic-tag { display: inline-block; font-size: 11.5px; padding: 2px 9px; margin: 0 4px 6px 0; border-radius: 999px; background: var(--blue-bg); color: var(--blue); font-weight: 500; }
  .side-kv { display: flex; justify-content: space-between; padding: 5px 0; border-top: 1px solid var(--border-lt); font-size: 12.5px; }
  .side-kv span:first-child { color: var(--muted); }

  /* Interactive Leaderboard & Progression Tab */
  .filter-bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }
  .prog-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 16px; }
  .prog-card { border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; background: #fff; }
  .prog-card h4 { margin: 0 0 10px; font-size: 14.5px; display: flex; justify-content: space-between; }
  .bar-row { margin-bottom: 10px; }
  .bar-lbl { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; }
  .bar-track { height: 14px; background: #edf1f5; border-radius: 4px; position: relative; overflow: hidden; }
  .bar-s1 { position: absolute; left: 0; top: 0; bottom: 0; background: #b9d5f4; border-radius: 4px; }
  .bar-st { position: absolute; left: 0; top: 0; bottom: 0; background: #1f7e5f; border-radius: 4px; }
  .drop-pill { font-size: 11px; font-weight: 700; color: var(--coral); background: var(--coral-bg); padding: 1px 6px; border-radius: 4px; }
  .track-pill { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }
  .tr-A0 { background: var(--blue-bg); color: var(--blue); }
  .tr-A1 { background: #f3e8ff; color: #6b21a8; }
  .tr-B { background: var(--mint-bg); color: var(--mint); }
  .tr-Native { background: #fef3c7; color: #92400e; }
  .tr-Random { background: #f3f4f6; color: #4b5563; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="gh-header">
  <div class="gh-repo-row">
    <div class="gh-title">
      <span>🧬</span>
      <span class="org">bdfe-bench</span><span style="color:#8c959f">/</span><span class="repo">bdfe-open</span>
      <span class="gh-pill">Public Preview</span>
      <span class="gh-pill">BDFE-v3.1</span>
    </div>
    <div class="gh-actions">
      <button id="btnEn" class="btn lang-active" onclick="setLang('en')">English README</button>
      <button id="btnZh" class="btn" onclick="setLang('zh')">中文 README</button>
      <a class="btn" href="http://21.130.252.10:8928" target="_blank">📄 Paper PDF Preview</a>
      <button class="btn primary" onclick="navigator.clipboard.writeText('git clone https://github.com/bdfe-bench/bdfe-open.git && pip install -e .[test] && bdfe smoke');this.textContent='Copied!';setTimeout(()=>this.textContent='<> Quick Install',1400)">&lt;&gt; Quick Install</button>
    </div>
  </div>
  <div class="gh-tabs">
    <div id="tab-code" class="gh-tab active" onclick="switchTab('code')">&lt;&gt; Code</div>
    <div id="tab-lb" class="gh-tab" onclick="switchTab('lb')">📊 Leaderboard &amp; Local → Global <span class="cnt-badge">22 rows</span></div>
    <div id="tab-docs" class="gh-tab" onclick="switchTab('docs')">🔍 Audit &amp; Docs <span class="cnt-badge">3 guides</span></div>
  </div>
</div>

<div class="wrap">
  <!-- TAB 1: CODE & README -->
  <div id="view-code" class="code-layout">
    <div>
      <div class="gh-box">
        <div class="gh-box-hdr">
          <div class="crumbs" id="crumbs"><a href="javascript:loadDir('')">bdfe-open</a></div>
          <div style="color:var(--muted);font-size:12px">branch: <b>main</b> · <code>BDFE-v3.0-hardened</code> · 0 secrets / 0 internal paths</div>
        </div>
        <div id="tree-container"></div>
        <div id="file-viewer" class="hidden">
          <div class="gh-box-hdr" style="background:#fff;border-top:1px solid var(--border-lt)">
            <span id="fv-name" style="font-weight:600;font-family:monospace"></span>
            <button class="btn" onclick="closeFile()">✕ Back to Directory</button>
          </div>
          <pre id="fv-code" class="file-code"></pre>
        </div>
      </div>

      <div class="gh-box">
        <div class="gh-box-hdr">
          <span id="readme-hdr" style="font-weight:600">📖 README.md</span>
          <div style="display:flex;gap:6px">
            <button class="btn" onclick="setLang('en')">EN</button>
            <button class="btn" onclick="setLang('zh')">中文</button>
          </div>
        </div>
        <div id="readme-en" class="md-body">__README_EN__</div>
        <div id="readme-zh" class="md-body hidden">__README_ZH__</div>
      </div>
    </div>

    <div class="side-card">
      <h4>About</h4>
      <p><b>Biomolecular Design's First Exam (BDFE)</b>: unified benchmark &amp; air-gapped Harbor harness comparing frontier models, coding agents, and 28 specialists across 539 targets (proteins, RNA, DNA, small molecules).</p>
      <div style="margin-bottom:14px">
        <span class="topic-tag">biomolecular-design</span>
        <span class="topic-tag">protein-design</span>
        <span class="topic-tag">rna-design</span>
        <span class="topic-tag">coding-agents</span>
        <span class="topic-tag">harbor</span>
        <span class="topic-tag">icml-2027</span>
      </div>
      <div class="side-kv"><span>Dataset</span><b>BDFE-v3.1 (539 targets)</b></div>
      <div class="side-kv"><span>Evaluator</span><b>BDFE-v3.0-hardened</b></div>
      <div class="side-kv"><span>Tasks / Cells</span><b>13 tasks / 9 cells</b></div>
      <div class="side-kv"><span>Bootstrap</span><b>508 clusters (2,000 reps)</b></div>
      <div class="side-kv"><span>Offline Smoke</span><b>bdfe smoke (&lt;1s, CPU)</b></div>
      <div class="side-kv"><span>License</span><b>Apache-2.0</b></div>
      <div style="margin-top:14px;padding:10px 12px;background:var(--mint-bg);border:1px solid #b7e2ce;border-radius:6px;font-size:12.5px;color:var(--mint)">
        <b>✓ Richman 4-Worker Audited</b><br/>
        All P0/P1 execution, Harbor air-gap, JSON parser, subset scoring &amp; hygiene checks verified via <code>pytest</code>.
      </div>
    </div>
  </div>

  <!-- TAB 2: LEADERBOARD & LOCAL -> GLOBAL -->
  <div id="view-lb" class="hidden">
    <div class="gh-box" style="padding:18px 22px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px">
        <div>
          <h2 style="margin:0;font-size:19px">Multi-Track Scoreboard (BDFE-v3.1 / BDFE-v3.0-hardened)</h2>
          <div style="font-size:12.5px;color:var(--muted)">Chance-corrected % across 9 populated cells (BDFE@1/@4) plus the 4-level Local → Global progression slices.</div>
        </div>
        <div class="filter-bar" id="track-filters">
          <button class="btn lang-active" onclick="filterTrack('ALL', this)">All Tracks</button>
          <button class="btn" onclick="filterTrack('A0', this)">Track A0 (Single-Shot)</button>
          <button class="btn" onclick="filterTrack('A1', this)">Track A1 (Harbor Agent)</button>
          <button class="btn" onclick="filterTrack('B', this)">Track B (Specialists)</button>
          <button class="btn" onclick="filterTrack('CTRL', this)">Controls (Native/Random)</button>
        </div>
      </div>
      <div class="tbl-wrap"><table id="sb-table"></table></div>
    </div>

    <div class="gh-box" style="padding:18px 22px">
      <h2 style="margin:0 0 4px;font-size:19px">Local → Global Progression (Stage-1 Geometry/Chemistry vs. Strict Global Pass@1)</h2>
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:12px">
        Light blue bar = <b>Stage-1 Local Geometry/Chemistry Pass %</b>; Emerald green bar = <b>Strict Global Refold/Oracle Pass %</b>. Notice how Harbor agents push Stage-1 near 98–100% while global folding still drops 63–69 pp.
      </div>
      <div id="prog-cards" class="prog-grid"></div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px">
      <div class="gh-box" style="padding:18px 22px">
        <h3 style="margin:0 0 8px;font-size:16px">M7 Discontinuous Motif Cliff (44 Targets, Pass@4)</h3>
        <div class="tbl-wrap"><table id="m7-table"></table></div>
      </div>
      <div class="gh-box" style="padding:18px 22px">
        <h3 style="margin:0 0 8px;font-size:16px">Track AT — 48-Target Matched Text-Only Control</h3>
        <div class="tbl-wrap"><table id="at-table"></table></div>
      </div>
    </div>

    <div class="gh-box" style="padding:18px 22px">
      <h3 style="margin:0 0 8px;font-size:16px">Track B — Top Audited Specialist per Task (28 Pre-2026 Models)</h3>
      <div class="tbl-wrap"><table id="tb-table"></table></div>
    </div>
  </div>

  <!-- TAB 3: AUDIT & DOCS -->
  <div id="view-docs" class="hidden">
    <div style="display:flex;gap:8px;margin-bottom:14px">
      <button class="btn lang-active" onclick="showDoc('audit',this)">Audit &amp; Fixes (Richman)</button>
      <button class="btn" onclick="showDoc('eval',this)">Evaluation Protocol</button>
      <button class="btn" onclick="showDoc('harbor',this)">Harbor Air-Gap Guide</button>
    </div>
    <div class="gh-box">
      <div id="doc-audit" class="md-body">__DOC_AUDIT__</div>
      <div id="doc-eval" class="md-body hidden">__DOC_EVAL__</div>
      <div id="doc-harbor" class="md-body hidden">__DOC_HARBOR__</div>
    </div>
  </div>
</div>

<script>
const SUMMARY = __SUMMARY_JSON__;
let curTrack = 'ALL';

function switchTab(t) {
  ['code','lb','docs'].forEach(k => {
    document.getElementById('tab-'+k).classList.toggle('active', k===t);
    document.getElementById('view-'+k).classList.toggle('hidden', k!==t);
  });
}

function setLang(lang) {
  const isEn = lang === 'en';
  document.getElementById('readme-en').classList.toggle('hidden', !isEn);
  document.getElementById('readme-zh').classList.toggle('hidden', isEn);
  document.getElementById('readme-hdr').textContent = isEn ? '📖 README.md' : '📖 README_ZH.md';
  document.getElementById('btnEn').classList.toggle('lang-active', isEn);
  document.getElementById('btnZh').classList.toggle('lang-active', !isEn);
  switchTab('code');
}

function showDoc(key, btn) {
  ['audit','eval','harbor'].forEach(k => document.getElementById('doc-'+k).classList.toggle('hidden', k!==key));
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('lang-active'));
  btn.classList.add('lang-active');
}

function copyCode(btn) {
  const txt = btn.closest('.code-box').querySelector('pre code').textContent;
  navigator.clipboard.writeText(txt);
  btn.textContent = 'Copied!';
  setTimeout(() => btn.textContent = 'Copy', 1200);
}

async function loadDir(rel) {
  document.getElementById('file-viewer').classList.add('hidden');
  document.getElementById('tree-container').classList.remove('hidden');
  const res = await fetch('/api/tree?path=' + encodeURIComponent(rel));
  const data = await res.json();
  // Breadcrumbs
  const parts = rel ? rel.split('/') : [];
  let cHtml = '<a href="javascript:loadDir(\'\')">bdfe-open</a>';
  let acc = '';
  parts.forEach(p => {
    acc = acc ? acc + '/' + p : p;
    cHtml += ' <span>/</span> <a href="javascript:loadDir(\'' + acc + '\')">' + p + '</a>';
  });
  document.getElementById('crumbs').innerHTML = cHtml;
  let rows = '';
  if (rel) {
    const parent = parts.slice(0, -1).join('/');
    rows += `<div class="tree-row" onclick="loadDir('${parent}')"><span>📁</span><span>..</span><span></span></div>`;
  }
  for (const e of data.entries) {
    const ico = e.is_dir ? '📁' : (e.name.endsWith('.py') ? '🐍' : (e.name.endsWith('.md') ? '📄' : (e.name.endsWith('.png') ? '🖼️' : '📃')));
    const sz = e.is_dir ? '' : (e.size > 1024 ? (e.size/1024).toFixed(1) + ' KB' : e.size + ' B');
    const fn = e.is_dir ? `loadDir('${e.path}')` : `openFile('${e.path}')`;
    rows += `<div class="tree-row" onclick="${fn}"><span>${ico}</span><span>${e.name}</span><span class="tree-size">${sz}</span></div>`;
  }
  document.getElementById('tree-container').innerHTML = rows;
}

async function openFile(rel) {
  switchTab('code');
  const res = await fetch('/api/file?path=' + encodeURIComponent(rel));
  const data = await res.json();
  document.getElementById('tree-container').classList.add('hidden');
  document.getElementById('file-viewer').classList.remove('hidden');
  document.getElementById('fv-name').textContent = rel + ' (' + data.size.toLocaleString() + ' bytes)';
  const lines = data.content.split('\n');
  document.getElementById('fv-code').innerHTML = lines.map((l, i) =>
    `<span class="ln">${i+1}</span>${l.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}`
  ).join('\n');
}

function closeFile() {
  document.getElementById('file-viewer').classList.add('hidden');
  document.getElementById('tree-container').classList.remove('hidden');
}

function filterTrack(tr, btn) {
  curTrack = tr;
  document.querySelectorAll('#track-filters button').forEach(b => b.classList.remove('lang-active'));
  btn.classList.add('lang-active');
  renderScoreboard();
}

function renderScoreboard() {
  const rows = SUMMARY.scoreboard.filter(r => {
    if (curTrack === 'ALL') return true;
    if (curTrack === 'CTRL') return r.track === 'Native' || r.track === 'Random';
    return r.track === curTrack;
  });
  let h = '<thead><tr><th>Track</th><th>Model / System</th><th>BDFE@1</th><th>BDFE@4</th><th>Local (4)</th><th>Seq IF (2)</th><th>Struct (3)</th><th>CoDes (4)</th><th>Macro3D (7)</th><th>Global (9)</th></tr></thead><tbody>';
  for (const r of rows) {
    const p4 = r.bdfe_p4 === null ? '—' : r.bdfe_p4.toFixed(2);
    h += `<tr><td><span class="track-pill tr-${r.track}">${r.track}</span></td><td><b>${r.model}</b></td><td><b>${r.bdfe_p1.toFixed(2)}</b></td><td>${p4}</td><td>${r.local_4.toFixed(2)}</td><td>${r.seq_if_2.toFixed(2)}</td><td>${r.struct_3.toFixed(2)}</td><td>${r.codesign_4.toFixed(2)}</td><td>${r.macro3d_7.toFixed(2)}</td><td>${r.global_9.toFixed(2)}</td></tr>`;
  }
  h += '</tbody>';
  document.getElementById('sb-table').innerHTML = h;
}

function renderProgression() {
  const keys = ['A0:GPT-6.3 Astra', 'A1:GPT-6.2 Sol', 'A1:GPT-6.3 Astra', 'A0:GPT-6.2 Sol', 'A1:Kimi K3.1 Pro', 'A1:GLM-5.4'];
  let h = '';
  for (const k of keys) {
    const lvls = SUMMARY.local_to_global_stage_progression[k];
    if (!lvls) continue;
    h += `<div class="prog-card"><h4><span>${k}</span><span style="font-size:11.5px;color:var(--muted)">Stage-1 → Strict</span></h4>`;
    for (const r of lvls) {
      h += `<div class="bar-row"><div class="bar-lbl"><span>${r.level_label.replace(/ \(.*\)/,'')}</span><span>${r.stage1_pct.toFixed(1)}% → <b>${r.strict_pct.toFixed(1)}%</b> <span class="drop-pill">−${r.stage_drop_pp.toFixed(1)} pp</span></span></div>` +
           `<div class="bar-track"><div class="bar-s1" style="width:${r.stage1_pct}%"></div><div class="bar-st" style="width:${r.strict_pct}%"></div></div></div>`;
    }
    h += '</div>';
  }
  document.getElementById('prog-cards').innerHTML = h;

  let m7 = '<thead><tr><th>System</th><th>Stage 1</th><th>Pred. Motif</th><th>ESM Global</th><th>PTX Global</th><th>Drop</th></tr></thead><tbody>';
  for (const r of SUMMARY.m7_stage_cliff) {
    m7 += `<tr><td><b>${r.model}</b></td><td>${r.stage1_geom}/44</td><td>${r.stage2a_motif}/44</td><td><b>${r.stage2b_esm}/44</b></td><td><b>${r.stage2b_protenix}/44</b></td><td><span class="drop-pill">−${r.drop_pp.toFixed(1)} pp</span></td></tr>`;
  }
  document.getElementById('m7-table').innerHTML = m7 + '</tbody>';

  let at = '<thead><tr><th>Model</th><th>A0 (No-Tool)</th><th>AT (Text-Only)</th><th>A1 (Harbor)</th><th>Refusals</th></tr></thead><tbody>';
  for (const r of SUMMARY.track_at_48) {
    at += `<tr><td><b>${r.model}</b></td><td>${r.a0_pass}/48 (${r.a0_pct}%)</td><td><b>${r.at_pass}/48 (${r.at_pct}%)</b></td><td>${r.a1_pass}/48 (${r.a1_pct}%)</td><td>${r.a1_refusals} → ${r.at_refusals}</td></tr>`;
  }
  document.getElementById('at-table').innerHTML = at + '</tbody>';

  let tb = '<thead><tr><th>Task</th><th>Top @1 Specialist</th><th>Pass@1</th><th>Top @4 Specialist</th><th>Pass@4</th></tr></thead><tbody>';
  for (const [tid, v] of Object.entries(SUMMARY.track_b_per_task_best)) {
    tb += `<tr><td><b>${tid}</b></td><td>${v.p1_model}</td><td>${v.p1_score.toFixed(2)}%</td><td>${v.p4_model}</td><td><b>${v.p4_score.toFixed(2)}%</b></td></tr>`;
  }
  document.getElementById('tb-table').innerHTML = tb + '</tbody>';
}

loadDir('');
renderScoreboard();
renderProgression();
</script>
</body>
</html>
"""


def build_index_html() -> str:
    en_html = simple_md_to_html((REPO_ROOT / "README.md").read_text(encoding="utf-8"))
    zh_html = simple_md_to_html((REPO_ROOT / "README_ZH.md").read_text(encoding="utf-8"))
    audit_html = simple_md_to_html((REPO_ROOT / "docs/audit_and_fixes.md").read_text(encoding="utf-8"))
    eval_html = simple_md_to_html((REPO_ROOT / "docs/evaluation.md").read_text(encoding="utf-8"))
    harbor_html = simple_md_to_html((REPO_ROOT / "docs/harbor.md").read_text(encoding="utf-8"))
    summary_raw = SUMMARY_PATH.read_text(encoding="utf-8")
    return (
        HTML_TEMPLATE
        .replace("__README_EN__", en_html)
        .replace("__README_ZH__", zh_html)
        .replace("__DOC_AUDIT__", audit_html)
        .replace("__DOC_EVAL__", eval_html)
        .replace("__DOC_HARBOR__", harbor_html)
        .replace("__SUMMARY_JSON__", summary_raw)
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", "/index.html"):
            self._send(200, build_index_html().encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/tree":
            qs = parse_qs(parsed.query)
            rel = qs.get("path", [""])[0]
            body = json.dumps({"path": rel, "entries": list_dir_entries(rel)}).encode("utf-8")
            self._send(200, body, "application/json")
            return
        if path == "/api/file":
            qs = parse_qs(parsed.query)
            rel = qs.get("path", [""])[0]
            content, size = read_repo_file(rel)
            body = json.dumps({"path": rel, "size": size, "content": content}).encode("utf-8")
            self._send(200, body, "application/json")
            return
        # Serve static assets (PNG figures, etc.)
        rel = path.lstrip("/")
        fpath = (REPO_ROOT / rel).resolve()
        if str(fpath).startswith(str(REPO_ROOT.resolve())) and fpath.is_file():
            ctype, _ = mimetypes.guess_type(str(fpath))
            self._send(200, fpath.read_bytes(), ctype or "application/octet-stream")
            return
        self._send(404, b"Not Found", "text/plain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8936)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"BDFE GitHub-style preview serving {REPO_ROOT} on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
