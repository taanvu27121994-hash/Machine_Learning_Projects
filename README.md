# 菜品识别训练与推理

## 餐盘融合推理（yolo2）

默认模式同时运行长边 512 的目标检测、640 的语义分割和 512 的实例分割。两个分割模型对同一像素给出不同结果时，使用随机森林选择轮廓。它在已有的 11 个训练场景上学习，使用了 64,328 个分歧像素。计数时，语义概率支持且没有与已有框重复的实例可以补入检测结果。[融合代码](pipeline/precision_fusion.py) · [融合权重](runs_v2/fusion/pixel_gate.xml)

在仓库根目录、已激活的 Python 3.13 环境中运行以下命令。演示使用仓库自带的餐盘图片，结果默认保存到 `pipeline_results/`。

```powershell
python -m pip install -r requirements.txt
python -X utf8 pipeline/run_full_pipeline.py --demo --preview
```

使用自己的图片时，将 `--demo` 换为 `--image "餐盘.jpg"`。加 `--conservative-count` 可保留同样的分割轮廓并关闭实例补框。加 `--mode original` 可复现原演示的 512 双模型配置。

| 指标 | 原演示 | 默认融合 | 融合＋保守计数 |
| --- | ---: | ---: | ---: |
| 验证集菜品 mIoU | 67.55% | 80.02% | 80.02% |
| 验证集整盘计数全对 | 255/438 | 275/438 | 252/438 |
| 测试集菜品 mIoU | 73.53% | 80.03% | 80.03% |
| 测试集整盘计数全对 | 6/8 | 5/8 | 6/8 |
| 测试集漏检 / 误检 | 3 / 2 | 2 / 2 | 3 / 1 |
| 测试集 CPU 单图中位耗时（原评测） | 127.4 ms | 198.9 ms | 198.6 ms |
| 测试集 CPU 单图中位耗时（发布前复测） | 392.4 ms | 782.2 ms | 781.1 ms |

验证集的 438 张图来自 6 个场景，包含同场景变体。测试集有 8 张图。菜品 mIoU 是对有真值的菜品类别取平均，整盘计数全对要求每类份数都正确。耗时统计模型推理与掩码融合，不含透视矫正和界面绘制。默认模式在测试集中找回了一个漏检，但整盘计数全对的图片少了一张。测试集塔塔酱 IoU 仍为 0。[验证结果](pipeline_results/precision_validation.json) · [测试结果](pipeline_results/precision_test.json)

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
