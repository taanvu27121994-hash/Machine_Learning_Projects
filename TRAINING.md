# 训练与导出

本页说明检测与分割基线的训练和导出。当前 `yolo2` 分支的错检漏检复核、像素融合和三个 v2 基础模型见 [training 训练目录](training/README.md)。

## 环境

原训练环境为 Windows x64、Python 3.13.5、Ultralytics 8.4.211、PyTorch 2.10.0+cu128、CUDA 12.8，GPU 为 RTX 4060 Laptop。已有兼容环境可直接使用它的 Python。新环境用以下命令。训练和推理各使用自己的虚拟环境，推理所需的 Python 和 OpenCV 版本记录在 requirements.txt 中。

~~~powershell
py -3.13 -m venv .venv-train
$py = '.\.venv-train\Scripts\python.exe'
& $py -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-training.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

纯 CPU 电脑可把 PyTorch 安装命令的索引改为 https://download.pytorch.org/whl/cpu，并在训练命令中加 --device cpu。默认 --device auto 会检测 CUDA 并选择 GPU 或 CPU。GPU 内存紧张时可调小 --batch。

对应安装命令见 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/#v2100)。

## 准备数据

取得课程提供的原始图片和掩码。数据可放在仓库根目录，保持以下结构，也可通过命令参数传入其他位置。

~~~
06-食物分割-训练集/
  XTrain/
  yTrain/
06-食物分割-测试集/
  XTest/
  yTest/
~~~

~~~powershell
& $py -X utf8 detection/food_detector.py prepare
& $py -X utf8 semantic/train_semantic.py --prepare-only
~~~

如果原始数据在别处，在上面两个命令末尾都追加 --original-train '训练集目录' --original-test '测试集目录'。目标检测使用 XTrain 和 XTest，语义分割还需要 yTrain 和 yTest。语义分割从已准备的检测数据读取同名图片，因此先运行检测的 prepare。

- 检测训练、验证和测试分别为 723、445、8 张。仓库的 training_data/detection_labels.json 记录原图指纹、校对后的归一化矩形框和划分。
- 语义分割训练、验证和测试分别为 730、438、8 张，按拍摄场景划分。同一 RGB 掩码的三个通道存的是类别编号，准备脚本将它转为单通道编号 PNG。0 为合并后的背景，1 至 31 为菜品，255 为训练时忽略的像素。原训练用的 8007a 果冻标注修正也保留在脚本中。
- 生成的图片和标注分别位于 detection/dataset/ 和 semantic/dataset/。如果要根据修改后的标注重新生成，先将旧的生成目录改名保留。

语义分割格式见 [Ultralytics 语义分割文档](https://docs.ultralytics.com/tasks/semantic/)。

## 训练与测试

~~~powershell
& $py -X utf8 detection/food_detector.py train --name food_yolo26n
& $py -X utf8 semantic/train_semantic.py --name food_yolo26n_sem
~~~

| 方法 | 训练输入 | 默认批大小 | 最大轮数 | 早停耐心值 |
| --- | --- | --- | --- | --- |
| YOLO26n | 416 | 24 | 80 | 20 |
| YOLO26n-sem | 416 | 16 | 60 | 15 |

训练初始化使用各自 model/ 目录里的预训练 .pt。两种方法新训练的最佳模型都写入各自 runs/运行名/weights/best.pt，修改 --name 可保留多次训练结果。语义分割的现有 ONNX 推理脚本按长边 512 运行，表中的 416 是原训练设置。

检测可在独立测试集计算指标并导出带框图片，或用训练环境打开摄像头。省略 --weights 时使用仓库自带的 best.pt。

~~~powershell
& $py -X utf8 detection/food_detector.py evaluate
& $py -X utf8 detection/food_detector.py camera --index 0
~~~

源代码推理、摄像头和 ONNX 模型使用方式见 [README](README.md)。

## 导出新的 ONNX

~~~powershell
& $py -m pip install onnx==1.20.1
& $py -X utf8 detection/food_detector.py export --weights 'detection/runs/food_yolo26n/weights/best.pt' --output 'detection/runs/food_yolo26n/food_yolo26n.onnx'
~~~

检测导出使用动态输入和原始检测头，后处理由 infer.py 完成。生成新 ONNX 后，可在复制出的推理目录里用它替换 model/food_yolo26n.onnx 做回归检查。

语义分割的打包脚本使用训练目录中的最优权重和 results.csv，导出动态输入 ONNX，用 8 张测试图检查 PyTorch 和 ONNX 输出，并从现有检测离线 ZIP 取 Windows 运行环境。将 --detector-zip 改为下载后的检测 ZIP 路径。生成包同时包含新模型、512 测试报告和运行脚本。

~~~powershell
& $py -X utf8 semantic/build_release.py --run-dir 'semantic/runs/food_yolo26n_sem' --detector-zip 'D:\下载\food-detection-windows-x64.zip' --output 'semantic/runs/food-segmentation-512-windows-x64.zip'
~~~
