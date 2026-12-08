# yolo2_feat_rectify

针对 `yolo2` 餐盘视图矫正（tray rectification）的独立实验工程。只读引用 `yolo2` 的模型和数据，**不修改 `yolo2` 任何文件**。

## 目标

现有 `yolo2/pipeline/homography_nutrition.py` 的 `rectify_tray()` 已经能用，但存在三个可量化的问题：

1. 托盘掩码边缘误差大（预测掩码 IoU 约 0.84），导致四角偏移。
2. 四边拟合失败时会退回 `minAreaRect`；真实帧上约 27% 的样本走回退路径。
3. 输出固定 `480x300`（AR=1.600），与真实托盘 42:26（AR=1.615）不一致，面积系统性低估约 0.95%。

本工程分三阶段：

- **R1**：复刻基线、修正输出比例、补齐评测指标（角点误差、托盘覆盖率、边界贴合、面积 CV），并在 1241 张真实帧 + 合成视角上建立可信基线。
- **R2**：多假设四角选择（现有 4 边 / minAreaRect / 轮廓近似 / 亚像素精修 / 消失点一致性），用边缘线拟合质量 + 掩码一致性 + 几何合理性打分，替代“一失败就回退”的逻辑。
- **R3**：学习式四角模型，原图 → 4 通道热力图，不依赖语义掩码；随机单应变换 + 已知 H 生成精确角点标签，ResNet18 + FPN 头，峰值邻域 soft-argmax 亚像素。真实帧角点中位数 2.6 px（R2 16.4 px）。

R1/R2 不训练任何模型，仅使用 numpy + OpenCV；R3 需要 `yolo2_feat_rectify\.venv`（torch cu126 + GPU）。

## 目录

```
yolo2_feat_rectify/
├─ R3_1_单图测试_四角矫正.cmd      # 双击选图 / 拖拽图片
├─ R3_2_测试集批量_对比面板.cmd
├─ R3_3_下游评测.cmd
├─ config.py                 # 路径、42x26、480x297 等常量
├─ rectify/
│  ├─ baseline.py            # 复刻 yolo2 现有算法（带出处注释）
│  ├─ geometry.py            # R2 多假设 + 亚像素 + 消失点一致性
│  ├─ audit.py               # 真实帧审计
│  ├─ metrics.py             # 角点 L2、AR、覆盖率、边界、面积 CV
│  ├─ data.py                # 读取原图/掩码、43→34 remap、伪真值、ONNX 预测
│  ├─ synthetic.py           # 已知 H 的 6 个投影视角
│  ├─ visualize.py           # 四角叠加 / 拉正对比图
│  └─ r3/                    # R3 学习式四角模型
│     ├─ labels.py           # 伪真值四角 + 随机单应采样
│     ├─ dataset.py          # 随机视角数据集 + 热力图目标
│     ├─ model.py            # ResNet18+FPN、局部 soft-argmax、focal loss
│     ├─ train.py            # 训练循环（CUDA）
│     └─ evaluate.py         # 合成/真实帧评测
├─ scripts/
│  ├─ 01_audit_baseline.py   # R1 全量审计
│  ├─ 02_synthetic_benchmark.py
│  ├─ 03_compare_r1_r2.py    # R2 审计 + 对比 + 图
│  ├─ 04_demo_single_image.py
│  ├─ 05_make_report.py      # 仅从已保存 records 重新生成 comparison.md
│  ├─ 06_build_r3_labels.py  # R3 伪真值四角标签（无需 torch）
│  ├─ 07_train_r3.py         # R3 训练
│  ├─ 08_evaluate_r3.py      # R3 评测 + 对比报告
│  ├─ 09_visualize_r3.py     # 四角叠加 + 拉正对比面板
│  ├─ 10_downstream_r3.py    # 下游影响：面积 CV / 覆盖率 / 边界
│  └─ 11_demo_single_image.py # 单图推理（供 R3_1 cmd 调用）
├─ checkpoints/r3/           # last.pt / best.pt
├─ .venv/                    # R3 训练环境（torch cu126，不推送 git）
└─ results/
   ├─ baseline_records.json / baseline_summary.json
   ├─ r2_records.json / r2_summary.json
   ├─ synthetic_records.json / synthetic_summary.json
   ├─ comparison.json / comparison.md
   ├─ r3_labels.json / r3_history.json / r3_summary.json
   ├─ r3_synthetic_records.json / r3_real_records.json / r3_comparison.json
   ├─ r3_downstream_records.json / r3_downstream_summary.json / r3_downstream_report.md
   ├─ r3_report.md
   ├─ figures_r3/            # R3 拉正对比面板
   └─ figures/
```

## 指标

| 指标 | 含义 |
|---|---|
| `quality_ok` | 基线：四角几何合法；R2：几何合法 + 置信度 ≥0.65 + 拉正后前景覆盖率 ≥0.60 |
| `fallback` | 方法名包含 fallback / minAreaRect / resize / no_candidate |
| `corner_px` | 预测四角与伪真值/合成真值的平均 L2 距离（像素，允许循环移位对齐） |
| `corner_norm` | 角点误差 / 托盘对角线 |
| `projected_ar` | 原图投影四边形的平均宽高比（不是物理 42:26） |
| `extent_iou` | 四边形与“托盘+食物”范围（排除餐具）的 IoU |
| `fg_coverage` | 拉正后输出图中前景（托盘+食物+餐具）的像素占比 |
| `fg_border` | 输出图四条边 4% 带宽内的前景占比 |
| `area_cv` | 同一张托盘在多个视角下食物面积（cm²）的变异系数 |

真实帧角点误差使用真值掩码的 `approxPolyDP` 伪真值，可能有 10~20 px 的参考误差；**合成视角（已知 H）是更严格的几何指标**。

## 复现

在 `yolo2_feat_rectify` 目录下使用 yolo2 的便携运行环境：

```bat
set PY=..\yolo2\runtime\python.exe

:: R1：全量真实帧基线（1241 训练 + 8 测试，真值掩码 + 预测掩码）
%PY% -B -I scripts\01_audit_baseline.py

:: 合成视角（每 40 张取 1 张训练图 + 8 张测试图）
%PY% -B -I scripts\02_synthetic_benchmark.py --train-step 40

:: R2：每 3 帧取 1 帧，和同一批基线帧对比
%PY% -B -I scripts\03_compare_r1_r2.py --step 3

:: 单图可视化
%PY% -B -I scripts\04_demo_single_image.py ..\06-食物分割-测试集\XTest\4003a.jpg

:: 只重新生成报告（不跑模型）
%PY% -B -I scripts\05_make_report.py

:: R3：标签 → 训练 → 评测（训练需 .venv + CUDA）
set PYV=.venv\Scripts\python.exe
%PY% -B -I scripts\06_build_r3_labels.py
%PYV% -u -B -I scripts\07_train_r3.py --epochs 40 --batch 32 --lr 3e-4
%PYV% -u -B -I scripts\08_evaluate_r3.py
%PYV% -u -B -I scripts\09_visualize_r3.py
%PYV% -u -B -I scripts\10_downstream_r3.py
```

`--no-pred` 可跳过语义 ONNX，只做纯几何审计。

## 本次结果（详见 results\comparison.md）

真实帧抽样 422 帧（训练集每 3 帧取 1 + 全部 8 张测试图）：

| 场景 | 指标 | baseline | R2 |
|---|---|---|---|
| 真值掩码（纯几何） | fallback | 26.5% | **7.1%** |
| 真值掩码 | 角点中位数 | 20.1 px | **16.4 px** |
| 真值掩码 | extent IoU | 0.915 | **0.919** |
| 预测掩码（端到端） | fallback | 31.8% | **11.1%** |
| 预测掩码 | 质量通过率 | 85.3% | 82.9% |
| 预测掩码，仅通过样本 | 角点中位数 | 18.8 px | **15.3 px** |
| 合成 6 视角，真值掩码 | 角点中位数 | 12.16 px | **8.66 px** |
| 合成 6 视角，真值掩码 | area CV | 0.0245 | **0.0182** |
| 合成 6 视角，预测掩码 | area CV | 0.2164 | **0.1856** |

结论：R2 明显降低了回退率并改善了真值掩码下的几何精度；端到端仍受语义托盘掩码质量限制。R2 没有达到“角点中位数 <2 px”的目标，那需要 R3 的学习式 4 角点模型。

## 说明

- 预测掩码来自 `yolo2/runs_v2/sem_v2_512/food_yolo26n_sem_v2_uint8.onnx`（34 类）。
- 真实帧参考角点由真值掩码的 `approxPolyDP` 生成；如果参考本身退回 `minAreaRect`，记录中会带 `gt_method` 标记，`approx_gt_only` 汇总会排除这些样本。
- `results/` 中的数字是本次实验的实际输出，不是预设值。
