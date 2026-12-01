# 菜品识别训练与推理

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
