"""Export, verify, and package the trained food semantic segmentation model."""
from __future__ import annotations

import argparse
import colorsys
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "dataset"
RUN = ROOT / "runs" / "food_yolo26n_sem"
TEST_OUTPUT = ROOT / "runs" / "test_inference_512"
PACKAGED_NAME = "菜品语义分割_同学版"
BUNDLE = PROJECT / f"{PACKAGED_NAME}_Windows_x64.zip"


def dump(path, value, encoding="utf-8"):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding=encoding)


def run(*args, **kwargs):
    command = [str(arg) for arg in args]
    return subprocess.run(command, check=True, **kwargs)


def image_paths():
    return sorted(path for path in (DATA / "images" / "test").iterdir()
                  if path.suffix.lower() in {".jpg", ".jpeg"})


def export_and_predict(work, run_dir):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT / "detection" / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(PROJECT / "detection" / ".cache" / "matplotlib")
    import cv2
    import numpy as np
    import onnx
    from ultralytics import YOLO

    snapshot = work / "food_yolo26n_sem.pt"
    shutil.copy2(run_dir / "weights" / "best.pt", snapshot)
    model = YOLO(str(snapshot), task="semantic")
    classes = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))
    assert list(model.names.values()) == [item["name"] for item in classes]
    reference = work / "pytorch"
    reference.mkdir()
    for sample in image_paths():
        frame = cv2.imdecode(np.frombuffer(sample.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        results = model.predict(frame, verbose=False, imgsz=512, rect=True, device="cpu")
        mask = results[0].semantic_mask.data.detach().cpu().numpy().astype(np.uint8)
        assert mask.shape == frame.shape[:2]
        np.save(reference / f"{sample.stem}.npy", mask)

    path = model.export(format="onnx", imgsz=416, dynamic=True, opset=17, simplify=False,
                        quantize=32, nms=None, batch=1, device="cpu")
    graph = onnx.load(path)
    assert len(graph.graph.input) == len(graph.graph.output) == 1
    output = graph.graph.output[0].type.tensor_type
    assert len(output.shape.dim) == 3 and output.elem_type == onnx.TensorProto.UINT8
    props = {row.key: row.value for row in graph.metadata_props
             if row.key in {"version","license","docs","stride","task","imgsz","names","channels"}}
    props["description"] = "YOLO26n semantic segmentation for 31 food classes and background"
    props["checkpoint_sha256"] = sha256(snapshot.read_bytes()).hexdigest()
    onnx.helper.set_model_props(graph, props)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    print("ONNX checked:", path)


def prepare_runtime(work, detector_zip):
    bundle_root = work / PACKAGED_NAME
    bundle_root.mkdir()
    with ZipFile(detector_zip) as package:
        previous, = (name for name in package.namelist() if name.endswith("/model/classes.json"))
        previous_labels = json.loads(package.read(previous))
        previous_labels = {row["name"]: row for row in previous_labels}
        for member in package.infolist():
            source = member.filename.split("/", 1)
            if len(source) != 2 or not source[1].startswith(("runtime/", "licenses/")) or member.is_dir():
                continue
            dest = bundle_root / source[1]
            if not dest.resolve().is_relative_to(bundle_root.resolve()):
                raise ValueError(f"Archive member escapes release folder: {member.filename}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with package.open(member) as input_file, dest.open("wb") as file:
                shutil.copyfileobj(input_file, file)

    classes = json.loads((DATA / "classes.json").read_text(encoding="utf-8"))
    assert len(classes) == 32
    for index, item in enumerate(classes):
        name = item["name"]
        if index:
            item["display"] = previous_labels[name]["display"]
            item["label_zh"] = previous_labels[name]["label_zh"]
            rgb = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.74, 0.98)
            item["color_rgb"] = [round(part * 255) for part in rgb]
        else:
            item["display"], item["label_zh"], item["color_rgb"] = "Background", "背景", [0,0,0]
    (bundle_root / "model").mkdir()
    dump(bundle_root / "model" / "classes.json", classes)
    shutil.copy2(work / "food_yolo26n_sem.onnx", bundle_root / "model" / "food_yolo26n_sem.onnx")
    shutil.copy2(ROOT / "infer_semantic.py", bundle_root / "infer_semantic.py")

    for name, arguments in (
        ("打开图片或视频.cmd", "--preview %*"),
        ("摄像头实时分割.cmd", "--camera 0 %*"),
        ("运行分割示例.cmd", "--demo --preview"),
    ):
        (bundle_root / name).write_text(
            '@echo off\n"%~dp0runtime\\python.exe" -B -X utf8 "%~dp0infer_semantic.py" '
            + arguments + "\nif errorlevel 1 pause\n", encoding="ascii"
        )
    demo = bundle_root / "示例"
    demo.mkdir()
    shutil.copy2(DATA / "images" / "test" / "4003a.jpg", demo / "餐盘.jpg")
    return bundle_root


def metrics(confusion, names):
    import numpy as np

    tp = np.diag(confusion)
    true_count = confusion.sum(axis=1)
    area = true_count + confusion.sum(axis=0) - tp
    present = true_count > 0
    overlap = np.divide(tp, area, where=area > 0, out=np.zeros_like(tp, dtype=float))
    food_present = present.copy()
    food_present[0] = False
    return {
        "pixel_accuracy": float(tp.sum() / max(1, confusion.sum())),
        "mean_iou_evaluated_classes": float(overlap[present].mean()),
        "food_mean_iou": float(overlap[food_present].mean()),
        "evaluated_food_classes": int(food_present.sum()),
        "iou": {name: (float(overlap[i]) if present[i] else None) for i, name in enumerate(names)},
    }


def evaluate_portable(work, write_results):
    import cv2
    import numpy as np

    release = work / PACKAGED_NAME
    assert sys.flags.isolated and all(Path(path).is_relative_to(release) for path in sys.path)
    sys.path.insert(0, str(release))
    import infer_semantic as app

    segmenter = app.Segmenter()
    names = [row["name"] for row in segmenter.classes]
    classes = len(names)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    rows = []
    for sample in image_paths():
        frame = app.image_read(sample)
        target = cv2.imdecode(np.frombuffer((DATA / "masks" / "test" / f"{sample.stem}.png").read_bytes(), np.uint8),
                              cv2.IMREAD_GRAYSCALE)
        expected = np.load(work / "pytorch" / f"{sample.stem}.npy", allow_pickle=False)
        mask = segmenter.predict(frame)
        assert mask.shape == target.shape == expected.shape
        assert int(mask.max()) < classes
        valid = target != 255
        bins = target[valid].astype(np.int64) * classes + mask[valid]
        tally = np.bincount(bins, minlength=classes**2).reshape((classes,classes))
        confusion += tally
        agree = float(np.mean(expected == mask))
        assert agree > 0.985, (sample.name, agree)
        rows.append({"image": sample.name, "onnx_vs_pytorch_pixel_match": agree,
                     **metrics(tally, names)})
        if write_results:
            annotation = segmenter.render(frame, mask, segmenter.regions(mask))
            app.image_write(TEST_OUTPUT / "叠图" / f"{sample.stem}.jpg", annotation)
            app.image_write(TEST_OUTPUT / "掩码" / f"{sample.stem}.png", mask)
    summary = {"test_images": len(rows), "classes": classes, "inference_max_side": app.MAX_SIDE,
               "mean_onnx_vs_pytorch_pixel_match": sum(row["onnx_vs_pytorch_pixel_match"] for row in rows)/len(rows),
               **metrics(confusion, names), "images": rows}
    assert len(rows) == 8
    print({name: summary[name] for name in ("pixel_accuracy","mean_iou_evaluated_classes","food_mean_iou",
                                            "evaluated_food_classes","mean_onnx_vs_pytorch_pixel_match")})
    if write_results:
        dump(TEST_OUTPUT / "测试结果.json", summary)
        dump(release / "测试评估.json", summary)
        shutil.copy2(TEST_OUTPUT / "叠图" / "4003a.jpg", release / "示例" / "参考叠图.jpg")


def write_instructions(release, run_dir):
    summary = json.loads((release / "测试评估.json").read_text(encoding="utf-8"))
    with (run_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
        epochs = list(csv.DictReader(handle))
    best = max(epochs, key=lambda row: float(row["metrics/mIoU"]))
    notes = f"""菜品语义分割 · Windows 64 位 CPU 离线版

把整个 ZIP 解压到可写目录后使用。包内附 Python、OpenCV 和 ONNX Runtime。
支持 31 种菜品和背景，模型为 YOLO26n-sem 的训练后 ONNX。默认推理最长边为 512 像素。

1. 双击「运行分割示例.cmd」，查看随包餐盘的分割结果。
2. 双击「打开图片或视频.cmd」，选择图片或视频。结果保存在包内的「分割结果」文件夹。
3. 双击「摄像头实时分割.cmd」打开摄像头，预览窗口中按 Q 或 Esc 退出。

图片输出分割叠图、单通道像素类别图 PNG 和统计 JSON。
视频输出带分割颜色的 MP4 和逐帧区域统计 JSONL。音轨留在原视频中。
同一颜色代表同一菜品类别，区域统计按像素面积计算。
英文图例和中文类别映射见 model/classes.json。像素类别图的数值直接对应其中的 id。

本地训练使用 {len(epochs)} 轮，最佳验证 mIoU 为 {float(best['metrics/mIoU']):.4f}。
交付模型以 {summary['inference_max_side']} 输入在 8 张测试图上复测，mIoU 为 {summary['mean_iou_evaluated_classes']:.4f}（含背景），
{summary['evaluated_food_classes']} 种实际出现菜品的 mIoU 为 {summary['food_mean_iou']:.4f}，
像素准确率 {summary['pixel_accuracy']:.4f}。逐图与逐类结果见 测试评估.json。
原始图片采样场景较少，验证集未覆盖所有菜品，测试结果以这 8 张餐盘图为限。

命令提示符调用示例
runtime\\python.exe -B -X utf8 infer_semantic.py --demo
runtime\\python.exe -B -X utf8 infer_semantic.py "D:\\示例\\餐盘.mp4"
runtime\\python.exe -B -X utf8 infer_semantic.py --camera 1

若电脑提示缺少 Microsoft Visual C++ 运行库，可以使用官方 x64 安装程序：
https://aka.ms/vs/17/release/vc_redist.x64.exe
上游模型源码：https://github.com/ultralytics/ultralytics
"""
    (release / "使用说明.txt").write_text(notes, encoding="utf-8-sig")


def verify_media(work, release):
    import cv2
    import numpy as np

    smoke = work / "中文路径 验证"
    smoke.mkdir()
    py = release / "runtime" / "python.exe"
    script = release / "infer_semantic.py"
    output = smoke / "推理输出"
    run(py, "-B", "-X", "utf8", script, "--demo", "--output", output, cwd=smoke)
    image_mask, = output.glob("*/像素类别图.png")
    mask = cv2.imdecode(np.frombuffer(image_mask.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (256,416) and int(mask.max()) > 0
    source = smoke / "餐盘检测 试播.mp4"
    frame = cv2.imdecode(np.frombuffer((release/"示例"/"餐盘.jpg").read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    frames = 20
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (416,256))
    try:
        assert writer.isOpened()
        for index in range(frames):
            writer.write(cv2.convertScaleAbs(frame, alpha=1, beta=index//5))
    finally:
        writer.release()
    run(py, "-B", "-X", "utf8", script, source, "--output", output, cwd=smoke)
    video, = output.glob("*/分割视频.mp4")
    trace = video.parent / "逐帧区域.jsonl"
    with trace.open(encoding="utf-8") as file:
        trace_rows = [json.loads(line) for line in file]
    assert [row["frame"] for row in trace_rows] == list(range(frames))
    assert all(row["regions"] for row in trace_rows)
    cap = cv2.VideoCapture(str(video))
    try:
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == frames and cap.read()[0]
    finally:
        cap.release()
    print("Media verification: image and 20 video frames passed.")
    try:
        run(py, "-B", "-X", "utf8", script, "--camera", "0", "--frames", "12", "--headless", cwd=smoke)
    except subprocess.CalledProcessError as error:
        print(f"Camera verification unavailable (exit {error.returncode}).")
    else:
        print("Camera verification: 12 frames passed.")


def package(run_dir, detector_zip, output):
    for required in (run_dir / "weights" / "best.pt", run_dir / "results.csv", detector_zip, DATA / "data.yaml"):
        if not required.is_file():
            raise FileNotFoundError(required)
    if output.exists():
        raise FileExistsError(output)
    (TEST_OUTPUT / "叠图").mkdir(parents=True, exist_ok=True)
    (TEST_OUTPUT / "掩码").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="semantic-release-", dir=ROOT) as dirname:
        work = Path(dirname)
        export_and_predict(work, run_dir)
        release = prepare_runtime(work, detector_zip)
        py = release / "runtime" / "python.exe"
        run(py, "-B", "-X", "utf8", __file__, "--evaluate-only", work)
        write_instructions(release, run_dir)

        provisional = work / "release.zip"
        with ZipFile(provisional, "x", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
            for file in sorted(release.rglob("*")):
                if file.is_file():
                    bundle.write(file, Path(release.name) / file.relative_to(release))
        relocated = work / "重新解压 检查"
        with ZipFile(provisional) as bundle:
            assert bundle.testzip() is None
            bundle.extractall(relocated)
        verify_media(work, relocated / PACKAGED_NAME)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(provisional, output)
        print("Ready:", output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--detector-zip", type=Path)
    parser.add_argument("--output", type=Path, default=BUNDLE)
    parser.add_argument("--evaluate-only", type=Path)
    config = parser.parse_args()
    if config.evaluate_only:
        evaluate_portable(config.evaluate_only, write_results=True)
    else:
        if config.detector_zip is None:
            parser.error("--detector-zip is required to provide the Windows runtime.")
        package(config.run_dir.resolve(), config.detector_zip.resolve(), config.output.resolve())
