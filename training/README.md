# 复现菜品识别训练

本目录包含两个训练入口。局部菜品分类器用于复核容易认错的候选框；像素融合模型用于在语义分割和实例分割意见不一致时选择轮廓。两者都能在 CPU 上训练。像素融合训练会调用仓库里已有的三个 ONNX 模型。[局部分类器源码](train_crop_review.py) · [像素融合源码](train_pixel_fusion.py)

## 数据与环境

在 `yolo2` 分支的仓库根目录运行下面的 PowerShell 命令。复测使用 Windows x64、Python 3.13.13 和下列固定版本的依赖。课程照片和掩码由每位成员按下面的目录布局在本地准备。[依赖版本](requirements.txt)

```text
工作目录/
  Machine_Learning_Projects/     ← 仓库根目录
  06-食物分割-训练集/{XTrain,yTrain}/
  06-食物分割-测试集/{XTest,yTest}/
```

训练脚本按图名中的拍摄场景分组，11 个场景用于训练，6 个场景的 438 张图用于验证。另有 8 张课程测试图。场景划分、原始类别和用于评估整盘份数的校对框都已纳入版本控制。[场景划分](scenes.json) · [类别表](../training_data/classes.csv) · [框标注](../training_data/detection_labels.json)

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r training/requirements.txt
$train = '../06-食物分割-训练集'
$test = '../06-食物分割-测试集'
$out = 'runs/reproduce'
```

## 训练与评测

```powershell
& $py -X utf8 training/train_crop_review.py --original-train $train --output "$out/crop_classifier.xml"
& $py -X utf8 training/train_pixel_fusion.py --original-train $train --output "$out/pixel_gate.xml"
& $py -X utf8 tools/evaluate_crop_review.py --split validation --original-train $train --crop-model "$out/crop_classifier.xml" --pixel-gate "$out/pixel_gate.xml" --output "$out/validation.json"
& $py -X utf8 tools/evaluate_crop_review.py --split test --original-test $test --crop-model "$out/crop_classifier.xml" --pixel-gate "$out/pixel_gate.xml" --output "$out/test.json"
```

| 模型 | 训练材料与参数 | 已发布的权重 |
| --- | --- | --- |
| 局部菜品分类器 | 10,474 个菜品裁剪、2,161 个背景裁剪；80 棵树，最大深度 14，随机种子 31。XML 同时保存从训练场景统计的菜单搭配。 | [crop_classifier.xml](../runs_v2/fusion/crop_classifier.xml) |
| 像素融合模型 | 64,328 个有标注的分歧像素；32 棵树，最大深度 8，随机种子 42。 | [pixel_gate.xml](../runs_v2/fusion/pixel_gate.xml) |

本次从头重训后，像素融合 XML 与发布权重逐字节相同。局部分类器 XML 仅有三个树节点的浮点阈值相差约 0.000001 至 0.000002。用重训权重复测，8 张测试图的逐图和汇总结果均与已发布记录一致。

评测 JSON 中，`previous` 表示上一版默认融合，`relabel_0.60` 表示图像复核，`context_0.75` 表示当前默认的图像复核加菜单辅助。验证集整盘全对依次为 **275、283、327 张**，测试集依次为 **5、5、6 张**。与上一版相比，验证集误检由 125 降到 89，漏检由 125 降到 60。8 张测试图的误检、漏检各从 2 降到 1。计数改进后的测试集菜品分割 mIoU 为 80.03%。验证集含同场景变体，新菜单可用 `--no-menu-context` 仅启用图像复核。[完整验证记录](../pipeline_results/crop_validation.json) · [逐图测试记录](../pipeline_results/crop_test.json)

## 三个 YOLO 基础模型

若要重新训练基础模型，可查阅对应的训练源码、当时实际保存的参数和最佳权重。基础模型使用 PyTorch 和 Ultralytics 训练；仓库分别记录了训练环境与数据准备逻辑。[环境说明](../TRAINING.md) · [基础模型训练依赖](../requirements-training.txt) · [v2 数据准备及增强](../tools/prepare_enhanced_datasets.py)

| 模型 | 训练入口 | 训练参数与逐轮记录 | 最佳权重 |
| --- | --- | --- | --- |
| 菜品检测 | [train_detector_v2.py](../detection/train_detector_v2.py) | [参数](../runs_v2/det_v2_512/args.yaml) · [记录](../runs_v2/det_v2_512/results.csv) | [best.pt](../runs_v2/det_v2_512/weights/best.pt) |
| 语义分割 | [train_semantic_v2.py](../semantic/train_semantic_v2.py) | [参数](../runs_v2/sem_v2_512/args.yaml) · [记录](../runs_v2/sem_v2_512/results.csv) | [best.pt](../runs_v2/sem_v2_512/weights/best.pt) |
| 实例分割 | [train_seg.py](../instance/train_seg.py) | [参数](../runs_v2/inst_seg_512/args.yaml) · [记录](../runs_v2/inst_seg_512/results.csv) | [best.pt](../runs_v2/inst_seg_512/weights/best.pt) |
