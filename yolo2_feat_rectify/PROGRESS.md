# 进度记录

更新时间：2026-12-08

## 当前状态

R1 + R2 + R3 已完成，结果已生成。

- 工程：`D:\我的文件\机器学习PJ\yolo2_feat_rectify`
- 上游：`D:\我的文件\机器学习PJ\yolo2`（只读引用，源码/模型/数据未修改）
- 推理/标签环境：`yolo2\runtime\python.exe`（numpy 2.5.4 / OpenCV 5.0.0 / onnxruntime）
- 训练环境：**新建** `yolo2_feat_rectify\.venv`（Python 3.13.13 + torch 2.14.1+cu126 / torchvision 0.29.1 / opencv-headless / onnxruntime），不污染 yolo2 runtime
- GPU：RTX 4060 Laptop 8 GB；训练 12.8 分钟
- 新工程未初始化 git
- 注意：运行 Python 时在 `yolo2` 下自动生成了几个 `__pycache__` 缓存，源码无改动

## R1 已完成

- 复刻 `yolo2/pipeline/homography_nutrition.py` 的 `rectify_tray()` 到 `rectify/baseline.py`
- 输出规范从 480×300 改为 **480×297**（严格 42:26）
- 补齐指标：角点 L2、投影 AR、extent IoU、前景覆盖、边界带宽、面积 CV
- 真实帧全量审计：1241 训练 + 8 测试，真值掩码 + 预测掩码
- 基线结果：
  - 真值掩码：quality_ok 98.9%，fallback 26.7%，角点中位数约 20 px
  - 预测掩码：quality_ok 85.8%，fallback 31.6%，角点中位数约 21 px

## R2 已完成

`rectify/geometry.py` 实现：

- 多假设候选：现有 4 边 Huber、minAreaRect、轮廓近似、亚像素精修、消失点一致性
- 线拟合质量 + 边缘支持 + extent IoU + 前景覆盖 + 几何合理性 + VP 一致性打分
- 基线先验：R2 候选必须明显优于基线才替换，避免被噪声掩码带偏
- 连续置信度 + `quality_ok`（几何合法、score≥0.60、前景覆盖≥0.50）
- 亚像素边缘精修：沿边法向采样梯度、RANSAC 直线拟合、抛物线亚像素峰值
- 不训练任何模型

## 最终结果（422 帧真实抽样 + 240 个合成视角）

真实帧抽样：训练集每 3 帧取 1 + 全部 8 张测试图。

### 真值掩码（纯几何）

| 指标 | baseline | R2 |
|---|---|---|
| fallback | 26.5% | **7.1%** |
| 角点中位数 | 20.1 px | **16.4 px** |
| 角点均值 | 19.7 px | **18.1 px** |
| extent IoU | 0.915 | **0.919** |
| 前景覆盖 | 0.861 | **0.876** |
| 边界贴合 | 0.602 | **0.681** |

### 预测掩码（端到端）

| 指标 | baseline | R2 |
|---|---|---|
| fallback | 31.8% | **11.1%** |
| quality_ok 通过率 | 85.3% | 82.9% |
| 全部输出角点中位数 | 22.6 px | **20.3 px** |
| 通过样本数 | 360 | 350 |
| 通过样本角点中位数 | 18.8 px | **15.3 px** |
| 通过样本角点均值 | 26.2 px | **17.9 px** |
| 通过样本 extent IoU | 0.836 | **0.869** |

### 合成视角（已知 Homography，6 视角/张，240 个）

| 指标 | baseline | R2 |
|---|---|---|
| 真值掩码角点中位数 | 12.16 px | **8.66 px** |
| 真值掩码 area CV | 0.0245 | **0.0182** |
| 预测掩码 area CV | 0.2164 | **0.1856** |

R2 连续分数对“好矫正”（角点误差 ≤ 对角线 5%）的 AUROC：**0.891**。

## R3 已完成（2026-12-08）

学习式四角模型：**原图 → 四角热力图**，不依赖语义分割掩码。

- 标签：`pseudo_gt_quad()` 伪真值；1232/1241 训练帧可训练（99.3%），测试 8/8
- 训练样本：随机单应变换（旋转 ±14°、缩放 0.86–1.20、透视抖动 ±5%，25% 近似原视角）；
  已知 H 使变换后的角点成为精确监督
- 划分：15 场景训练（1087 帧）、8001a+8007a 验证（145 帧）、测试集 8 帧全部留出
- 模型：ResNet18（ImageNet 预训练）+ FPN 上采样头 → 4 通道 stride-4 热力图；
  峰值邻域局部 soft-argmax 亚像素（**不要用全图 soft-argmax**，背景概率会把坐标拖向中心 ~100 px）
- 训练：40 epoch，batch 32，AdamW lr 3e-4，AMP；最终采用第 40 轮权重（`last.pt` 复制为 `best.pt`）
- 早期 bug：全局 soft-argmax 导致验证 107 px；同一权重改成局部解码后 2.59 px

### 最终结果

| 口径 | baseline | R2 | **R3** |
|---|---|---|---|
| 合成视角，8 张留出测试图（48 视角）中位数 | 3.93 px | 3.87 px | **1.62 px** |
| 合成视角，全采样（240 视角）中位数 | 12.16 px | 8.66 px | **1.27 px** |
| 真实帧（R2 同批 422 帧）中位数 | 20.07 px | 16.38 px | **2.61 px** |
| 真实测试 8 帧中位数 | 3.94 px | 4.11 px | **1.33 px** |
| 真实全量 1249 帧 | — | — | 中位数 2.63 / 均值 3.27 px |

- 好矫正率（真实帧，误差 ≤ 对角线 5%）：98.7%
- 置信度阈值：验证场景 5% 分位 = 0.0535，真实帧通过率 98.4%
- 推理：9.2 ms/帧（GPU，batch 16）
- 长尾：16/1249 帧（1.3%）真实帧误差 >20 px，个别帧完全定位失败
- 合成验证场景：中位数 1.60 px，均值 6.60 px，p95 38 px（均值被少数失败帧抬高）

### 视觉验证与下游影响（2026-12-08）

`scripts/09_visualize_r3.py` 生成 12 张面板（8 张测试 + 4 张已知难帧），每张含原图
GT/R3/R2 四角叠加 + 三种拉正结果，保存在 `results\figures_r3\`。

`scripts/10_downstream_r3.py` 在 240 个相同合成视角上对比拉正质量：

| 方法 | 质量通过率 | 角点中位数 | extent IoU | 前景覆盖 | 边界贴合 | 面积 CV 均值 | 面积 CV 中位数 |
|---|---|---|---|---|---|---|---|
| gt/baseline | 0.867 | 12.16 px | 0.895 | 0.901 | 0.704 | 0.0245 | 0.0095 |
| gt/r2 | 0.858 | 8.66 px | 0.904 | 0.907 | 0.764 | 0.0182 | 0.0043 |
| **R3** | **0.963** | **1.27 px** | 0.883 | **0.932** | **0.927** | **0.0056** | 0.0051 |

- R3 面积 CV 均值约为 R2 的 1/3、baseline 的 1/4；中位数与 R2 相当（R2 均值被少数失败视角拉高）
- 边界贴合 0.93 vs R2 0.76：拉正后托盘真正铺满画面边缘
- 注意：不能用 `baseline.quad_metrics` 的 AR 1.32–1.92 / 对称性门槛筛 R3 合成视角，
  俯仰视角下正确四边形的投影 AR 本来就会越界（会误杀一半样本）

### 长尾失败成因（视觉确认）

已知难帧 8001a55、8007a18 等为**画面内出现两只托盘**的场景：R3 把相邻托盘的边缘
一起卷进预测四边形，误差 76–80 px，且置信度反而偏高（0.088–0.092），阈值无法拦截。
后续可用多托盘检测/时序一致性或裁剪 ROI 解决；单托盘场景不触发。

### 产物

- `results/r3_labels.json`、`r3_split.json`、`r3_history.json`
- `results/r3_synthetic_records.json`、`r3_real_records.json`、`r3_summary.json`
- `results/r3_comparison.json`、`r3_report.md`
- `results/r3_downstream_records.json`、`r3_downstream_summary.json`、`r3_downstream_report.md`
- `results/figures_r3/*_panel.jpg`（12 张）
- `results/demo_r3/*_r3.jpg`（单图测试输出）
- `results/r3_train.log`、`r3_eval.log`、`r3_downstream.log`、`r3_torch_install.log`
- `checkpoints/r3/last.pt`、`best.pt`（= 第 40 轮）
- 代码：`rectify/r3/{labels,dataset,model,train,evaluate}.py` + `scripts/06/07/08/09/10/11`
- 一键入口（双击）：
  - `R3_1_单图测试_四角矫正.cmd`（弹窗选图，可拖拽图片到 cmd 上）
  - `R3_2_测试集批量_对比面板.cmd`
  - `R3_3_下游评测.cmd`
  - 注意：cmd 调用 `.venv\Scripts\python.exe`，移动工程后 .venv 会失效，需重建

### 复现（R3）

```bat
cd /d D:\我的文件\机器学习PJ\yolo2_feat_rectify
set PYV=.venv\Scripts\python.exe

:: 标签统计（可用 yolo2 runtime）
..\yolo2\runtime\python.exe -B -I scripts\06_build_r3_labels.py

:: 训练（需 .venv + CUDA）
%PYV% -u -B -I scripts\07_train_r3.py --epochs 40 --batch 32 --lr 3e-4

:: 评测 + 对比报告
%PYV% -u -B -I scripts\08_evaluate_r3.py

:: 可视化面板 + 下游影响
%PYV% -u -B -I scripts\09_visualize_r3.py
%PYV% -u -B -I scripts\10_downstream_r3.py
```

## 结论与局限

1. R2 在纯几何和通过样本上明显优于基线，主要收益是回退率大幅下降。
2. 端到端瓶颈仍是语义托盘掩码质量；R2 更保守，通过率略降，但通过样本更准。
3. **没有达到“角点中位数 <2 px”**；R2 是几何启发式，继续调参收益有限。
4. 真实帧角点参考是 `approxPolyDP` 伪真值，存在约 10~20 px 参考误差；合成视角的已知 H 才是严格几何指标。
5. 合成预测掩码“全部输出”角点中位数反而 11.6→13.8 px，原因是 R2 把更多不确定样本标为不通过；只看通过样本是 10.0→6.95 px。

## 复现命令

```bat
cd /d D:\我的文件\机器学习PJ\yolo2_feat_rectify
set PY=..\yolo2\runtime\python.exe

%PY% -B -I scripts\01_audit_baseline.py
%PY% -B -I scripts\02_synthetic_benchmark.py --train-step 40
%PY% -B -I scripts\03_compare_r1_r2.py --step 3
%PY% -B -I scripts\04_demo_single_image.py ..\06-食物分割-测试集\XTest\4003a.jpg
%PY% -B -I scripts\05_make_report.py
```

## 产物位置

- 主报告：`results\comparison.md`
- 对比 JSON：`results\comparison.json`
- 基线记录：`results\baseline_records.json` / `baseline_summary.json`
- R2 记录：`results\r2_records.json` / `r2_summary.json`
- 合成视角：`results\synthetic_records.json` / `synthetic_summary.json`
- 对比图：`results\figures\`（8 张测试图的 gt/pred 对比 + demo）

## 下一步（未开始，需确认）

1. 把 R1/R2/R3 结果（含 `figures_r3` 面板与下游表）整理进课程报告或 PPT。
2. 导出 R3 为 ONNX，接入 `yolo2/pipeline` 替换/并联 `rectify_tray()`（当前 R3 只在实验工程内）。
3. 长尾修复：多托盘场景是已确认主因（8001a55 / 8007a18）。可选：帧内多实例检测后再裁剪 ROI、时序一致性、或对多托盘帧回退 R2。
4. 其它待定方向：难类专项、conformal 热量区间、开放集拒识、餐前餐后直接配准。

## 相关上游状态

- 原始数据已恢复到 `D:\我的文件\机器学习PJ\06-食物分割-训练集`（1241 图 + 掩码）和 `06-食物分割-测试集`（8 图 + 掩码）
- `yolo2\datasets_v2` 仍是精简副本，train 缺失；重训需用 `tools\prepare_enhanced_datasets.py` 重建到新目录
- `yolo2` 本地没有 `.git`；2026-12-04 曾推送 `yolo2` 分支到 GitHub
