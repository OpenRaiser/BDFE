<div align="center">

# 🧬 生物分子设计的第一次大考（BDFE）

**前沿大模型与代码智能体 vs. 领域专家模型在三维生物分子设计中的系统评测**

[![项目主页](https://img.shields.io/badge/项目主页-openraiser.github.io%2FBDFE-3b5bc4?style=flat-square)](https://openraiser.github.io/BDFE)
[![Dataset](https://img.shields.io/badge/数据集-BDFE--v3.1%20(539%20目标)-2864A8?style=flat-square)](#基准覆盖范围)
[![Evaluator](https://img.shields.io/badge/评测器-BDFE--v3.0--hardened-1F7E5F?style=flat-square)](guides/evaluation.md)
[![Tasks](https://img.shields.io/badge/任务数-13%20任务%20×%204%20大分子类别-C95237?style=flat-square)](#基准覆盖范围)
[![License](https://img.shields.io/badge/协议-Apache--2.0-5B6573?style=flat-square)](LICENSE)

[**English**](README.md) · [**简体中文**](README_ZH.md) · [**评测协议**](guides/evaluation.md) · [**Harbor 离线沙盒指南**](guides/harbor.md) · [**代码审计与修复记录**](guides/audit_and_fixes.md)

</div>

---

## ✨ 为什么需要 BDFE？

一个模型生成的蛋白骨架可以把不连续三维基序（motif）贴合到 **0.094 Å** 的亚埃精度，但经结构预测模型从头重折后，整体骨架却漂移了 **6.88 Å**。**BDFE** 是首个在统一 2026 时间切分数据集（**449 个独立 2026 PDB 结构 + 90 个从头设计规格，共 539 个目标**）上，横跨 **蛋白质、RNA、DNA、小分子** 四大类，公平对比 **10 个前沿大模型（单轮无工具 / 离线 Harbor 代码智能体）** 与 **28 个领域专家模型** 的三维设计评测基准。

<p align="center">
  <img src="assets/readme_hero_banner.png" alt="BDFE 主视觉：PDB 37XM 与 44 蛋白基序相空间崩塌" width="100%" />
  <br />
  <em><b>图 1.</b> 局部基序几何掩盖全局折叠崩塌。在 44 个不连续蛋白基序任务（Pass@4）上，GPT-6.3 Astra 在 Stage-1 几何检查几乎追平 RFdiffusion-MPNN（37 vs. 38），但在要求全局折叠一致性后断崖式跌至 4 vs. 25（Protenix 复核下进一步拉开至 3 vs. 28）。</em>
</p>

### 三大核心结论

- **局部化学 vs. 全局折叠的显著分叉**：在 10 组配对模型中，离线 Harbor 代码沙盒把局部化学得分大幅拉升 **+11.49 pp**（`[+8.61, +14.41]`），但对蛋白与 RNA 全局折叠仅带来 **+0.33 pp**（`[-0.31, +1.01]`）的微弱变化。
- **蛋白领域专家全面领跑，通用模型占优小分子与简单 RNA**：领域专家在全部 6 项蛋白任务上以 **46.98% vs. 16.57%**（`+30.41 pp`）大胜；GPT-6.3 Astra 领跑小分子任务均值（**92.78% vs. 55.98%**）与 RNA 均值（**31.33% vs. 18.17%**），但在 ≥3-stem 复杂 RNA 结节上仍被 ODesign 反超（`59.3%` vs. `12.0%`）。
- **通过 Stage-1 局部几何不等于可设计性**：即便把全局 RMSD/TM 阈值明确写入提示词，Astra 在 44 个基序上也仅从 `4 → 7`（仍远低于 RFdiffusion-MPNN 的 `25 / 28`）。

---

## 🗺️ 基准覆盖范围

BDFE 覆盖 **4 类分子 × 3 种输出模态**，形成 **9 个有效矩阵格、13 项子任务、539 个目标、508 个结构聚类 bootstrap 单元**：

<p align="center">
  <img src="assets/readme_architecture.png" alt="BDFE-v3.1 端到端架构与 13 项任务全景" width="100%" />
  <br />
  <em><b>图 2.</b> BDFE-v3.1 端到端评测架构（2026 脱敏目标 → Track A0 / 离线 Harbor A1 / 28 专家 Track B → 两阶段级联验证 → 9 格机会校正与从局部到全局报告）及四大分子类别 13 项任务全景。</em>
</p>

---

## ⚡ 快速上手（无需 GPU 即可跑通冒烟测试与查看全赛道榜单）

```bash
git clone https://github.com/OpenRaiser/BDFE.git
cd BDFE

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"

# 1. 环境体检 + 零 GPU 合成样例冒烟测试（< 1 秒）
bdfe doctor
bdfe smoke

# 2. 校验内置脱敏官方结果（23,723 条官方记录与论文表 1 逐项对齐）
bdfe verify

# 3. 查看全部赛道总榜（A0 / A1 / AT / B / Native / Random）+ 从局部到全局掉点梯度
bdfe report --tracks A0,A1,AT,B,Native,Random --views scoreboard,progression
```

---

## 🚀 复现单模型（Track A0）与 Harbor 代码智能体（Track A1）

全部运行脚本均通过标准环境变量读取凭据（`OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 或自定义 `--base-url`），彻底清理了一切内部网关、私有路径与明文密钥。

### 1. 单模型无工具评测（Track A0）

```bash
export OPENAI_API_KEY="sk-..."

# 运行全部 13 项任务（539 目标 × 4 采样 = 2,156 次推理，支持配置哈希安全断点续跑）
bdfe run-a0 \
  --provider openai \
  --model gpt-4o \
  --data-dir ./data/bdfe_v3.1 \
  --run-dir ./runs/my-model-a0 \
  --tasks all \
  --k 4 \
  --concurrency 4

# 执行 Stage-1（CPU 几何/化学）或全量 Stage-1 + Stage-2（GPU 结构预测/对接）打分
bdfe score --run-dir ./runs/my-model-a0 --data-dir ./data/bdfe_v3.1 --stage all
```

### 2. 离线 Harbor 代码智能体评测（Track A1）

```bash
# 从仓库根目录构建可复现离线基础镜像（内置 Python、NumPy、SciPy、RDKit、Biopython、bdfe-tools；无神经折叠预测器）
docker build -f src/bdfe_open/harbor/Dockerfile -t bdfe-open-base:v3.1 .

# 启动 Harbor 代码智能体（25 轮、3,600 秒超时、network_mode: none 严格断网均已直接固化）
bdfe run-a1 \
  --model gpt-4o \
  --agent terminus-2 \
  --data-dir ./data/bdfe_v3.1 \
  --run-dir ./runs/my-model-a1 \
  --tasks all \
  --max-turns 25 \
  --timeout-sec 3600 \
  --concurrency 4

# 将你的 A0 / A1 结果直接与论文全赛道基线并排对比
bdfe report --run ./runs/my-model-a0 --run ./runs/my-model-a1 --views scoreboard,progression
```

> 提示：`bdfe run-a1` 支持 `--dry-run`，可在不启动 Docker 的情况下直接生成并检查所有 13 类任务的 `task.toml`、`instruction.md` 与同步版 `verifier.py`。

---

## 📊 全赛道总榜与「从局部到全局」分数梯度

### 全模型与四大维度榜单总览（`Overall → Protein → RNA → Molecule`）

<p align="center">
  <img src="assets/bdfe_leaderboard_overall.png" alt="BDFE Overall 总榜" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_protein.png" alt="BDFE Protein 蛋白设计榜单" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_rna.png" alt="BDFE RNA 设计榜单" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_molecule.png" alt="BDFE Small-Molecule 小分子设计榜单" width="100%" />
</p>

### 多赛道核心得分（机会校正后 %，`BDFE-v3.0-hardened`）

| 赛道 | 模型 / 对照 | BDFE@1 | BDFE@4 | 局部化学(4) | 序列逆折(2) | 三维骨架(3) | 共设计(4) | 大分子3D(7) | 全局折叠(9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A0** | **GPT-6.3 Astra** | **45.74** | **55.78** | **89.35** | 16.76 | 41.50 | 8.85 | 22.84 | 21.49 |
| **A0** | GPT-6.2 Sol | 29.87 | 39.14 | 71.00 | 9.88 | 14.22 | 3.75 | 8.24 | 8.60 |
| **A0** | Kimi K3.1 Pro | 12.60 | 16.50 | 29.89 | 7.66 | 2.69 | 0.62 | 1.51 | 2.88 |
| **A1** | **GPT-6.2 Sol (Harbor)** | **40.47** | — | **86.94** | 9.88 | 35.69 | 5.15 | 18.24 | 16.38 |
| **A1** | GPT-6.3 Astra (Harbor) | 35.13 | — | 74.47 | 16.20 | 29.61 | 7.54 | 17.00 | 16.82 |
| **A1** | Kimi K3.1 Pro (Harbor) | 21.25 | — | 62.99 | 7.88 | 1.36 | 1.25 | 1.30 | 2.76 |
| **A1** | GLM-5.4 (Harbor) | 19.83 | — | 55.72 | 5.66 | 3.33 | 0.00 | 1.43 | 2.37 |
| **B** | **最强领域专家合集 (28 模型)** | 42.05 | 50.49 | 61.17 | **36.49** | **49.22** | **28.94** | **37.63** | **37.38** |
| **Native** | 原生 PDB / 参考回放 | 46.38 | — | 91.86 | 30.61 | 21.75 | 31.23 | 27.17 | 27.93 |
| **Random** | 经验随机基线 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### 从局部到全局四级梯度（Stage-1 几何/化学 → 严格全局 Pass@1 掉点）

| 能力层级（互不相交，合计 539 目标） | 包含任务 | 目标数 | Astra A0（Stage-1 → Strict） | 掉点 | Sol A1（Stage-1 → Strict） | 掉点 |
|---|---|---:|---|---:|---|---:|
| **Level 1 · 局部化学约束** | M3, M4, M8b, M11 | 156 | `154/156 (98.7%)` → `138/156 (88.5%)` | `-10.3 pp` | `156/156 (100.0%)` → `134/156 (85.9%)` | `-14.1 pp` |
| **Level 2 · 全局序列逆折叠** | M1, M2 | 91 | `77/91 (84.6%)` → `15/91 (16.5%)` | `-68.1 pp` | `69/91 (75.8%)` → `9/91 (9.9%)` | `-65.9 pp` |
| **Level 3 · 全局三维骨架生成** | M5, M6, M9 | 138 | `106/138 (76.8%)` → `56/138 (40.6%)` | `-36.2 pp` | `135/138 (97.8%)` → `48/138 (34.8%)` | `-63.1 pp` |
| **Level 4 · 全局三维共设计** | M7, M8a, M8c, M10 | 154 | `121/154 (78.6%)` → `14/154 (9.1%)` | `-69.5 pp` | `108/154 (70.1%)` → `8/154 (5.2%)` | `-64.9 pp` |

<p align="center">
  <img src="assets/readme_local_to_global.png" alt="从局部到全局四级梯度与真实三维结构对比" width="100%" />
  <br />
  <em><b>图 3.</b> 从局部到全局四级能力梯度（浅色条 = Stage-1 局部几何/化学通过率，深色条 = 全局结构预测/对接严格通过率），右侧并列展示 β-三明治蛋白、VHH CDR3 抗体环、三维口袋配体与三茎 RNA 结节的真实 2026 案例。</em>
</p>

---

## 📂 开源目录结构

```text
bdfe-open/
├── README.md / README_ZH.md        # 中英文双语文档（含高清论文图表与复现命令）
├── pyproject.toml                  # 标准 Python 安装包，提供统一 `bdfe` 命令行入口
├── configs/run.example.yaml        # 无厂商绑定配置模板（OpenAI / Anthropic / 自定义网关）
├── docs/                           # 评测协议、Harbor 离线部署指南、代码审计与修复清单
├── assets/                         # 高清结果图与三维分子结构可视化图集
├── src/bdfe_open/
│   ├── cli.py                      # 统一 CLI（doctor / smoke / verify / run-a0 / run-a1 / score / report）
│   ├── schema.py                   # 13 任务定义、9 格矩阵、4 级从局部到全局指标组
│   ├── prompts.py                  # 冻结版 13 任务提示词模板（含 M7 显式全局门控开关）
│   ├── client.py                   # 加固多模型客户端（UTF-8 SSE、单调超时截止、安全重试、无 os._exit）
│   ├── runners/                    # 单模型 Track A0 与 Harbor 智能体 Track A1 执行器
│   ├── harbor/                     # 根目录可构建 Dockerfile、断网 compose、bdfe-tools 与同步 verifier
│   ├── evaluation/                 # 加固 Stage-1 门控、支持子集的评分器、508 聚类 Bootstrap 指标
│   ├── reporting/                  # 全赛道总榜与「从局部到全局」梯度命令行/Markdown/JSON 报表
│   └── resources/                  # 脱敏论文汇总数据、压缩官方结果记录、离线冒烟测试样例
├── scripts/                        # 脱敏数据导出脚本 & 仿 GitHub 开源项目交互预览服务
└── tests/                          # 自动化 pytest 回归套件（防泄漏体检、门控、Harbor 干跑、黄金分数对齐）
```

---

## 📖 引用

```bibtex
@inproceedings{bdfe2027,
  title     = {Biomolecular Design's First Exam: Frontier Models and Coding Agents vs. Specialists in 3D Design},
  author    = {BDFE Authors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```
