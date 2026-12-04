# 菜品识别训练与推理

## 餐盘融合推理（yolo2）

重新训练局部菜品分类器和像素融合模型时，从 [training 训练目录](training/README.md) 开始。目录包含训练源码、场景划分、运行命令，以及三个 YOLO 模型的训练记录和权重入口。

默认模式同时运行长边 512 的目标检测、640 的语义分割和 512 的实例分割。两个分割模型对同一像素给出不同结果时，使用随机森林选择轮廓。它在已有的 11 个训练场景上学习，使用了 64,328 个分歧像素。计数时，语义概率支持且没有与已有框重复的实例可以补入检测结果。[融合代码](pipeline/precision_fusion.py) · [融合权重](runs_v2/fusion/pixel_gate.xml)

在仓库根目录、已激活的 Python 3.13 环境中运行以下命令。演示使用仓库自带的餐盘图片，结果默认保存到 `pipeline_results/`。

```powershell
python -m pip install -r requirements.txt
python -X utf8 pipeline/run_full_pipeline.py --demo --preview
```

使用自己的图片时，将 `--demo` 换为 `--image "餐盘.jpg"`。遇到新菜单时，加 `--no-menu-context` 可仅用图像信息复核。加 `--conservative-count` 可保留融合分割轮廓，关闭实例补框及后续复核。加 `--mode original` 可复现原演示的 512 双模型配置。

### 本次更新：减少错检和漏检

默认模式会裁出候选框，用随机森林根据颜色、纹理和形状复核低置信候选的菜名。训练素材全部取自原有 11 个训练场景，共 10,474 个菜品裁剪样本和 2,161 个背景裁剪样本。补框时还会检查新增掩码被已有同类框覆盖的比例，避免把同一份菜的碎片重复计数。[推理实现](pipeline/crop_review.py) · [训练脚本](training/train_crop_review.py) · [模型权重](runs_v2/fusion/crop_classifier.xml)

对塔塔酱与人造黄油等已有的易混类别，默认模式还参考同盘其他菜品。至少有三种其他菜品得到可靠识别，且相近的训练菜单对候选类别给出一致判断时，系统才使用这条证据。补入新框还需要翻转图检测或实例分割提供位置支持。预览里的黄色“复核”框和结果 JSON 的 `review_method` 可用于检查改判。[识别示例](pipeline_results/crop_demo/7010a_report.jpg) · [逐框结果](pipeline_results/crop_demo/7010a_nutrition.json)

| 数据集与指标 | 上一版默认模式 | 仅图像复核 | 图像＋菜单辅助（本版默认） |
| --- | ---: | ---: | ---: |
| 验证集误检 / 漏检 | 125 / 125 | 116 / 116 | **89 / 60** |
| 验证集整盘计数全对 | 275/438 | 283/438 | **327/438** |
| 测试集误检 / 漏检 | 2 / 2 | 2 / 2 | **1 / 1** |
| 测试集整盘计数全对 | 5/8 | 5/8 | **6/8** |

仅用图像复核，整盘计数正确的验证图增加了 8 张。加入菜单辅助后，又增加了 44 张。验证集的 438 张图片来自 6 个场景，含同场景变体。8 张课程测试图中，`7010a` 的塔塔酱得到纠正，9 份菜品全部数对；`1005a` 仍漏掉蛋奶冻，`3004a` 仍多算一份番茄。改动作用于检测框和计数，测试集菜品分割 mIoU 与上一版同为 80.03%，营养估算仍按分割面积计算。[验证结果](pipeline_results/crop_validation.json) · [测试结果](pipeline_results/crop_test.json)

### 上一版像素融合实验

| 指标 | 原演示 | 上一版默认融合 | 融合＋保守计数 |
| --- | ---: | ---: | ---: |
| 验证集菜品 mIoU | 67.55% | 80.02% | 80.02% |
| 验证集整盘计数全对 | 255/438 | 275/438 | 252/438 |
| 测试集菜品 mIoU | 73.53% | 80.03% | 80.03% |
| 测试集整盘计数全对 | 6/8 | 5/8 | 6/8 |
| 测试集漏检 / 误检 | 3 / 2 | 2 / 2 | 3 / 1 |
| 测试集 CPU 单图中位耗时（原评测） | 127.4 ms | 198.9 ms | 198.6 ms |
| 测试集 CPU 单图中位耗时（发布前复测） | 392.4 ms | 782.2 ms | 781.1 ms |

菜品 mIoU 是对有真值的菜品类别取平均，整盘计数全对要求每类份数都正确。上表耗时来自上一版，统计模型推理与掩码融合，不含透视矫正和界面绘制。上一版默认模式在测试集中找回了一个漏检，但整盘计数全对的图片少了一张。测试集塔塔酱的分割 IoU 为 0。[上一版验证结果](pipeline_results/precision_validation.json) · [上一版测试结果](pipeline_results/precision_test.json)

## 单模型训练与推理

| 方法 | 输出 | 训练入口 | ONNX 推理入口 |
| --- | --- | --- | --- |
| YOLO26n 目标检测 | 31 种菜品的矩形框、置信度和各类别数量 | [food_detector.py](detection/food_detector.py) | [infer.py](detection/infer.py) |
| YOLO26n-sem 语义分割 | 31 种菜品与背景的像素类别图、彩色叠图和区域统计 | [train_semantic.py](semantic/train_semantic.py) | [infer_semantic.py](semantic/infer_semantic.py) |

两个方法均支持图片、视频和摄像头。目标检测长边为 416 像素，语义分割默认长边为 **512** 像素。标注和类别表中的菜名以仓库内各项目的 model/classes.json 为准。

## 直接运行 Windows 离线版

在仓库的 Releases 页面下载检测或语义分割 ZIP，完整解压后双击包内的示例、图片或视频、摄像头启动脚本。Windows 10/11 x64 可用 CPU 推理。运行包内附 Python、OpenCV 和 ONNX Runtime。

## 修改并运行推理源码

在仓库根目录打开 PowerShell，用 Windows x64 的 Python 3.13 建立推理环境。

~~~powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -X utf8 detection/infer.py --demo
& $py -X utf8 semantic/infer_semantic.py --demo
~~~

可以直接传入文件路径或摄像头编号。图片和视频使用 --preview 开启窗口，摄像头窗口按 Q 或 Esc 关闭。配置好 .venv 后，也可以双击各项目目录里的 CMD 脚本。

~~~powershell
& $py -X utf8 detection/infer.py 'D:\素材\餐盘.jpg' --preview
& $py -X utf8 detection/infer.py 'D:\素材\录制视频.mp4'
& $py -X utf8 semantic/infer_semantic.py 'D:\素材\录制视频.mp4'
& $py -X utf8 semantic/infer_semantic.py --camera 0
~~~

检测默认写入 detection/检测结果/，分割默认写入 semantic/分割结果/。视频生成标注 MP4 和逐帧统计 JSONL，音轨保留在输入视频。语义分割测试集的复测数据见 [512 评估](semantic/测试评估.json)，效果可查看 [参考叠图](semantic/示例/参考叠图.jpg)。

## 复现训练

[训练说明](TRAINING.md) 记录了 Python、PyTorch 和 CUDA 环境、数据准备、训练、检测测试和导出命令。仓库提供检测标注与划分、预训练权重、最佳训练权重和 ONNX 模型。复现时需要把课程提供的原图和原始掩码保存在本机。

上游代码和模型说明见 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)，第三方许可证和声明位于两个项目的 licenses/。
