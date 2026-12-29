# AstroMod-RSI

**递归自我改进：核心机制、失效模式与视触觉脉冲网络闭环验证** — 配套源码与实验结果仓库。

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Benchmark-Touch--and--Go%20Strict%20V1%20%2B%20DVTS--Bench-0F766E.svg)](#)
[![Paradigm](https://img.shields.io/badge/Setting-Source--Free%20Two--Level%20RSI-1B365D.svg)](#)

本仓库实现面向离线视触觉材质识别（18 类已知材质）的两层无源适应系统 **AstroMod-RSI**，支持在真实视触觉数据集 **Touch-and-Go (Strict V1)** 与内置零下载合成基准 **DVTS-Bench** 上一键复现 7 组对照与消融实验、5 类运行期偏移协议以及全部逐轮遥测与审计指标。

---

## 1. 方法概览

AstroMod-RSI 采用“内层参数适应 + 外层规则调节”的两层无源闭环结构（参数化弱二阶 RSI）：

1. **跨模态可靠性与伪标签筛选（`astromod_rsi/rsi/verifier.py`）**：
   - 对视觉（$v$）、触觉（$t$）与融合（$f$）三条预测流统一计算乘性可靠性 $R_m = C_m \sqrt{A_m T_m}$（分类确定性 $C_m$、跨视图抖动稳定性 $A_m$、前后半程时间一致性 $T_m$）；
   - 生成平方加权软共识伪目标，结合分支冲突惩罚、低覆盖回退与基于源域类别先验的配额约束筛选样本。
2. **星形胶质慢状态门控与冻结教师锚定（`astromod_rsi/models/lif_astrocyte.py`, `vt_snn.py`）**：
   - 仅更新脉冲神经网络（SNN）后端 **354,360** 个轻量适配参数（占含两路冻结 ResNet-18 前端整条管线的 **1.53%**）；
   - 以慢时间尺度活动状态调节每轮有效步长，配合通道发放率稳态损失与冻结源教师 KL 锚点 $D_{\mathrm{KL}}(P_{\theta_0}(x) \| P_{\theta}(x))$ 约束模型漂移，适应期不回放源域样本。
3. **外层无标签元调节与安全回滚（`astromod_rsi/rsi/meta_regulator.py`）**：
   - 每轮汇总六类（8 维标量）无标签遥测信号（跨模态分歧、时间一致性、预测分布偏移、脉冲稳态、参数漂移与教师偏离），按预设可审计规则更新学习率、筛选阈值、正则权重与模态先验，越界时自动恢复轮初快照。

---

## 2. 目录结构

```text
.
├── README.md
├── requirements.txt
├── astromod_rsi/
│   ├── data/
│   │   ├── touch_and_go.py              # Touch-and-Go Strict V1 数据加载与五类偏移协议（零会话重叠）
│   │   └── synthetic_dvts.py            # 内置 18 类动态视触觉合成基准 (DVTS-Bench)
│   ├── models/
│   │   ├── lif_astrocyte.py             # ATan 替代梯度 LIF 神经元与星形胶质慢状态门控
│   │   └── vt_snn.py                    # 双流视触觉 SNN、轻量残差适配层与三路读出头
│   ├── rsi/
│   │   ├── verifier.py                  # 三流可靠性估计、冲突过滤与源域先验配额筛选
│   │   ├── meta_regulator.py            # 六类无标签遥测外层调节器与安全回滚规则
│   │   └── loop.py                      # 七组对照/消融闭环主引擎与退化诊断审计
│   └── utils/
│       ├── seed.py                      # 随机种子与计算设备工具
│       └── plotting.py                  # 300 DPI 实验曲线与典型样本图生成
├── scripts/
│   ├── check_touch_and_go.py            # Touch-and-Go Strict V1 数据完整性与会话互斥预检
│   ├── extract_touch_and_go_features.py # T=6 多帧视觉/触觉特征提取与缓存脚本
│   ├── run_experiments.py               # 多随机种子七组对照与消融实验入口
│   └── run_touch_and_go.sh              # Touch-and-Go 五类偏移一键运行脚本
└── results/
    ├── touch_and_go_dynamic_shift/      # 主实验汇总 JSON、CSV 与图表（3 种子）
    ├── touch_and_go_natural_shift/      # 自然跨会话偏移结果（3 种子）
    ├── touch_and_go_visual_shift/       # 视觉退化偏移结果（种子 42）
    ├── touch_and_go_tactile_shift/      # 触觉偏移结果（种子 42）
    ├── touch_and_go_async_shift/        # 异步时延偏移结果（种子 42）
    └── synthetic_*/                     # DVTS-Bench 合成基准实验结果
```

> 各场景目录下的 `metrics_summary.json` 完整保存了逐轮指标、各随机种子终轮准确率、四类退化诊断统计及首个种子的外层控制轨迹，可直接核对论文全部表格与正文数值。

---

## 3. 主要实验结果摘要

### 3.1 Touch-and-Go Strict V1 复合动态偏移（`dynamic_shift`，3 种子，8 轮）

| 方法 | 留出准确率 (%) | 相对 B0 (pp) | Macro-F1 (%) | 源域变化 (pp) | 伪标签精确率 (%) | 错误共识率 (%) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static-SNN` (B0) | 49.67 ± 2.37 | 0.00 | 39.07 ± 3.06 | 0.00 | — | 5.01 | 0.123 |
| `Naive Self-Train` (B1) | 40.49 ± 6.97 | −9.18 | 24.04 ± 4.49 | −15.11 | 46.50 | 22.84 | 0.527 |
| `Multi-View TTA` (B2) | 49.49 ± 2.05 | −0.18 | 39.37 ± 3.20 | 0.00 | — | 5.01 | 0.113 |
| `CM-Only` (A) | 48.42 ± 2.99 | −1.25 | 31.50 ± 1.93 | −5.29 | 50.78 | 4.65 | 0.379 |
| `Astro-Only` (B) | 49.55 ± 1.39 | −0.12 | 39.16 ± 2.75 | −2.74 | 49.42 | 5.90 | 0.248 |
| `CM+Astro Fixed` (C) | 50.27 ± 1.77 | +0.60 | 39.94 ± 1.92 | −0.66 | 55.24 | 4.29 | 0.230 |
| `AstroMod-RSI` (F) | **50.33 ± 1.32** | **+0.66** | **40.17 ± 1.53** | **−0.66** | 54.79 | 4.65 | 0.226 |

### 3.2 DVTS-Bench 合成基准（`dynamic_shift`，3 种子，8 轮）

`Static-SNN` 为 `81.42% ± 4.29%`，`Naive Self-Train` 降至 `76.48%`（`−4.94 pp`，源域 `−12.87 pp`）；`CM-Only` 取得最高留出准确率 `86.48%`（`+5.06 pp`，源域 `−2.59 pp`），`CM+Astro Fixed` 与 `AstroMod-RSI` 分别为 `85.86%`（`+4.44 pp`，源域 `−0.19 pp`）与 `85.25%`（`+3.83 pp`，源域 `−0.46 pp`）。

---

## 4. 环境依赖与复现方法

### 安装依赖

```bash
pip install -r requirements.txt
```

### 方式 A：零下载复现（内置 DVTS-Bench 合成基准）

支持 `dynamic_shift`、`natural_shift`、`visual_shift`、`tactile_shift`、`async_shift` 五种偏移设置：

```bash
python scripts/run_experiments.py \
    --dataset synthetic \
    --regime dynamic_shift \
    --seeds 42 1024 2026 \
    --rounds 8 \
    --out-dir results/synthetic_dynamic_shift
```

### 方式 B：在真实 Touch-and-Go (Strict V1) 数据集上复现

准备包含 `processed/dataset/` 与 `splits/strict_v1/` 目录的 Touch-and-Go 数据集后，可分步或一键运行：

```bash
# 1. 数据完整性与零会话泄漏预检
python scripts/check_touch_and_go.py --data-dir /path/to/Touch-and-Go

# 2. 提取 T=6 多帧视觉与触觉特征缓存
python scripts/extract_touch_and_go_features.py \
    --data-dir /path/to/Touch-and-Go \
    --out-cache cache/touch_and_go_strict_v1_T6.pt \
    --backbone resnet18

# 3. 运行主实验（复合动态偏移，3 种子）
python scripts/run_experiments.py \
    --dataset touch_and_go \
    --cache cache/touch_and_go_strict_v1_T6.pt \
    --regime dynamic_shift \
    --seeds 42 1024 2026 \
    --rounds 8 \
    --out-dir results/touch_and_go_dynamic_shift
```

或者直接调用一键脚本运行全部五类偏移场景（可通过环境变量指定 `GPU_ID` 和 `PYTHON_BIN`）：

```bash
GPU_ID=0 PYTHON_BIN=python bash scripts/run_touch_and_go.sh /path/to/Touch-and-Go
```
