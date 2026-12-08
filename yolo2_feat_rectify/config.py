"""Shared paths and constants for the tray-rectification experiments."""
from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ML_ROOT = PROJECT.parent  # D:\我的文件\机器学习PJ
YOLO2 = ML_ROOT / "yolo2"  # read-only reference project

TRAIN_IMG = ML_ROOT / "06-食物分割-训练集" / "XTrain"
TRAIN_MASK = ML_ROOT / "06-食物分割-训练集" / "yTrain"
TEST_IMG = ML_ROOT / "06-食物分割-测试集" / "XTest"
TEST_MASK = ML_ROOT / "06-食物分割-测试集" / "yTest"

SEM_ONNX = YOLO2 / "runs_v2" / "sem_v2_512" / "food_yolo26n_sem_v2_uint8.onnx"
SEM_CLASSES = YOLO2 / "datasets_v2" / "semantic_34" / "classes.json"
NUTRITION_DB = YOLO2 / "pipeline" / "nutrition_db.json"

TRAY_W_CM = 42.0
TRAY_H_CM = 26.0
TRAY_AR = TRAY_W_CM / TRAY_H_CM  # 1.61538...
OUT_W = 480
OUT_H = int(round(OUT_W / TRAY_AR))  # 297, honours 42:26
OUT_H_LEGACY = 300  # old canonical size, kept for comparison

TRAY_ID = 32
CUTLERY_ID = 33
BACKGROUND_ID = 0

SEM_IMGSZ = 512
SEM_STRIDE = 32

RESULTS = PROJECT / "results"
FIGURES = RESULTS / "figures"
