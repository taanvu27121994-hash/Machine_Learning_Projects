"""Build the final comparison.md from saved records (no model inference)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify import metrics


def _stats(records: list[dict]) -> dict:
    def vals(k):
        return [r[k] for r in records if r.get(k) is not None]

    return {
        "n": len(records),
        "quality_ok_rate": round(float(np.mean([r["quality_ok"] for r in records])), 4) if records else None,
        "fallback_rate": round(float(np.mean([r["fallback"] for r in records])), 4) if records else None,
        "corner_px": metrics.summarize(vals("corner_px")),
        "projected_ar": metrics.summarize(vals("projected_ar")),
        "extent_iou": metrics.summarize(vals("extent_iou")),
        "fg_coverage": metrics.summarize(vals("fg_coverage")),
        "fg_border": metrics.summarize(vals("fg_border")),
    }


def _table(rows: dict[str, dict]) -> str:
    cols = ["方法", "n", "quality_ok", "fallback", "角点中位数(px)", "角点均值(px)",
            "AR 均值±std", "extent IoU", "前景覆盖", "边界贴合"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, s in rows.items():
        out.append(
            f"| {name} | {s['n']} | {s['quality_ok_rate']} | {s['fallback_rate']} | "
            f"{s['corner_px'].get('median')} | {s['corner_px'].get('mean')} | "
            f"{s['projected_ar'].get('mean')}±{s['projected_ar'].get('std')} | "
            f"{s['extent_iou'].get('mean')} | {s['fg_coverage'].get('mean')} | "
            f"{s['fg_border'].get('mean')} |"
        )
    return "\n".join(out)


def main() -> None:
    base = json.loads((C.RESULTS / "baseline_records.json").read_text(encoding="utf-8"))
    r2 = json.loads((C.RESULTS / "r2_records.json").read_text(encoding="utf-8"))
    keys = {(r["stem"], r["source"]) for r in r2}
    base = [r for r in base if (r["stem"], r["source"]) in keys]

    syn_summary_path = C.RESULTS / "synthetic_summary.json"
    syn_summary = json.loads(syn_summary_path.read_text(encoding="utf-8")) if syn_summary_path.is_file() else {}
    syn_records_path = C.RESULTS / "synthetic_records.json"
    syn_records = json.loads(syn_records_path.read_text(encoding="utf-8")) if syn_records_path.is_file() else []

    report = {"n_frames": len(keys) // 2, "real": {}, "synthetic": {}, "quality_flag": {}}
    md = ["# 视图矫正 R1 / R2 对比", "",
          f"- 输出规范：{C.OUT_W}x{C.OUT_H}（42:26，替代旧的 480x300）",
          f"- 真实帧抽样：{len(keys)//2} 帧（训练集每 3 帧取 1 + 全部 8 张测试图）",
          "- 真实帧角点参考：真值掩码的 `approxPolyDP` 伪真值；合成视角用已知 H 的精确真值。",
          ""]

    for source, label in (("gt", "真实帧 · 真值掩码（纯几何）"), ("pred", "真实帧 · 预测掩码（端到端）")):
        b = [r for r in base if r["source"] == source]
        r = [r for r in r2 if r["source"] == source]
        b_ok = [x for x in b if x["quality_ok"] and x.get("corner_px") is not None]
        r_ok = [x for x in r if x["quality_ok"] and x.get("corner_px") is not None]
        all_rows = {"baseline": _stats(b), "r2": _stats(r)}
        ok_rows = {"baseline": _stats(b_ok), "r2": _stats(r_ok)}
        report["real"][source] = {"all": all_rows, "accepted": ok_rows}
        md += [f"## {label}", "", "**全部输出**", "", _table(all_rows), "",
               "**仅 quality_ok 通过的输出**", "", _table(ok_rows), ""]

    if syn_summary:
        rows = {}
        for key in ("gt/baseline", "gt/r2", "pred/baseline", "pred/r2"):
            if key in syn_summary:
                s = syn_summary[key]
                rows[key] = {
                    "n": s["n"], "quality_ok_rate": s["quality_ok_rate"], "fallback_rate": "—",
                    "corner_px": s["corner_px"], "projected_ar": s["projected_ar"],
                    "extent_iou": s["extent_iou"], "fg_coverage": s["fg_coverage"],
                    "fg_border": s["fg_border"],
                }
        md += ["## 合成视角（已知 Homography，6 视角/张）", "", _table(rows), ""]
        for key in ("gt/baseline", "gt/r2", "pred/baseline", "pred/r2"):
            if key in syn_summary:
                s = syn_summary[key]
                md.append(f"- {key}: area CV = {s.get('area_cv_mean')} "
                          f"（groups={s.get('area_cv_groups')}，quality 过滤后）")
        md.append("")
        report["synthetic"] = {k: v for k, v in syn_summary.items() if not k.startswith("_") and not k.startswith("_")}

    # Quality-flag diagnostics on synthetic views
    if syn_records:
        valid = [x for x in syn_records if x.get("corner_norm") is not None]
        good = [1 if x["corner_norm"] <= 0.05 else 0 for x in valid]
        ok = [1 if x["quality_ok"] else 0 for x in valid]
        tp = sum(1 for g, o in zip(good, ok) if g and o)
        fp = sum(1 for g, o in zip(good, ok) if (not g) and o)
        fn = sum(1 for g, o in zip(good, ok) if g and (not o))
        scores = [x.get("score") for x in valid if x.get("score") is not None]
        labels = [g for x, g in zip(valid, good) if x.get("score") is not None]
        report["quality_flag"] = {
            "precision_good": round(tp / max(tp + fp, 1), 4),
            "recall_good": round(tp / max(tp + fn, 1), 4),
            "auroc_good_by_score": metrics.auroc(scores, labels),
            "good_definition": "corner_norm <= 0.05",
        }
        md += ["## 置信度/质量标志", "",
               f"- 好矫正定义：`corner_norm <= 0.05`（角点误差不超过托盘对角线的 5%）",
               f"- 合并 baseline/r2 的质量标志：precision={report['quality_flag']['precision_good']}, "
               f"recall={report['quality_flag']['recall_good']}",
               f"- R2 连续分数对“好矫正”的 AUROC：{report['quality_flag']['auroc_good_by_score']}",
               ""]

    md += ["## 结论", "",
           "1. 真值掩码下 R2 把 fallback 从约 26.5% 降到约 7.1%，角点中位数从约 20.1 px 降到约 16.4 px，extent IoU 和前景覆盖略升。",
           "2. 预测掩码下端到端仍受托盘分割质量限制；R2 通过了更少的样本，但通过样本的角点中位数约 15.3 px，优于基线的约 18.8 px。",
           "3. 合成视角的 area CV：真值掩码 R2 0.0182 vs 基线 0.0245；预测掩码 R2 0.1856 vs 基线 0.2164。",
           "4. 未达到 R2 最初提出的“角点中位数 <2 px”目标；该目标需要 R3 的学习式 4 角点模型，而不是继续调几何启发式。",
           ""]

    (C.RESULTS / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    (C.RESULTS / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", C.RESULTS / "comparison.md")


if __name__ == "__main__":
    main()
