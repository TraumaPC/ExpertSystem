"""Раздел 4.4: протокол сравнения прямого DeepLung и адаптера ExpertSystem.

Запуск: python research\\chapter4\\reproduce_4_4_comparison.py

Использует сохранённый протокол (expert_system_report.md, разд. 11.1) и при
недостатке численных отклонений выполняет сравнение на одной серии с теми же
весами и параметрами: predict_volume (прямой запуск) против run_inference
(адаптер ExpertSystem). Абсолютные пути пользователя в артефакты не пишутся.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DEEPLUNG = WORKSPACE / "DeepLung"
OUT = Path(__file__).resolve().parent
CACHE_DIR = DEEPLUNG / "data" / "preprocessed_smoke"
SERIES_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860"

for p in (str(ROOT), str(DEEPLUNG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.deeplung_runner import load_deeplung, run_inference
from deeplung.inference import load_volume_metadata, predict_volume

PARAMS = {
    "side_len": 144,
    "margin": 32,
    "batch_size": 1,
    "amp": False,
    "det_thresh": -1.5,
    "nms_threshold": 0.1,
    "min_diameter": 3.0,
    "max_candidates": None,
}
COLS = ["coordX", "coordY", "coordZ", "probability", "diameter_mm"]
SAVED_PROTOCOL = {
    "source": "expert_system_report.md (разд. 11.1), tests/compare_deeplung_adapter.py",
    "seriesuid": SERIES_UID,
    "device": "cpu",
    "max_candidates": None,
    "direct_count": 46,
    "adapter_count": 46,
    "exact_match_after_round6": True,
    "direct_timing_s": 146.955,
    "adapter_timing_s": 146.594,
    "numeric_deviation_measured": False,
}


def run_comparison() -> dict[str, Any]:
    meta = load_volume_metadata(str(CACHE_DIR), SERIES_UID)
    artifacts = load_deeplung(device="cpu")
    direct_df, direct_timing = predict_volume(
        artifacts.net, artifacts.get_pbb, artifacts.model_config, meta, artifacts.device, **PARAMS
    )
    adapter_df, adapter_info = run_inference(artifacts, meta, **PARAMS)

    direct = direct_df[COLS].reset_index(drop=True)
    adapter = adapter_df[COLS].reset_index(drop=True)
    exact6 = direct.round(6).equals(adapter.round(6))
    same_shape = direct.shape == adapter.shape
    deviations = {}
    if same_shape:
        diff = (direct.astype(np.float64) - adapter.astype(np.float64)).abs()
        for col in COLS:
            deviations[col] = float(diff[col].max())

    direct_s = float((direct_timing or {}).get("inference_seconds", float("nan")))
    adapter_s = float(((adapter_info or {}).get("timing") or {}).get("inference_seconds", float("nan")))
    return {
        "seriesuid": SERIES_UID,
        "device": "cpu",
        "params": PARAMS,
        "precision": "округление до 6 знаков после запятой + измерение максимального модуля разности по исходным float64",
        "direct_count": int(len(direct)),
        "adapter_count": int(len(adapter)),
        "exact_match_after_round6": bool(exact6),
        "max_abs_deviation": deviations,
        "direct_timing_s": direct_s,
        "adapter_timing_s": adapter_s,
        "timing_delta_s": abs(direct_s - adapter_s),
        "weights": "DeepLung/experiments/deeplung_dpn26/holdout/last.pt (общий для обоих запусков)",
        "config": "DeepLung/configs/luna16_dpn26.json (общий для обоих запусков)",
    }


def write_outputs(meas: dict[str, Any]) -> None:
    protocol = {"saved_protocol": SAVED_PROTOCOL, "fresh_measurement": meas}
    (OUT / "4_4_comparison_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    d = meas["max_abs_deviation"]
    s = SAVED_PROTOCOL
    rows = [
        ["Показатель", "Прямой запуск DeepLung", "Через ExpertSystem", "Результат сравнения"],
        ["Серия (seriesuid)", SERIES_UID, SERIES_UID, "одинаковая серия (кэш preprocessed_smoke)"],
        ["Устройство", "cpu", "cpu", "одинаковое"],
        ["Лимит кандидатов", "без лимита (None)", "без лимита (None)", "одинаковый"],
        ["Общие веса и параметры",
         "last.pt; side_len=144, margin=32, batch=1, amp=False, det_thresh=-1.5, nms=0.1, min_diam=3.0",
         "last.pt; side_len=144, margin=32, batch=1, amp=False, det_thresh=-1.5, nms=0.1, min_diam=3.0",
         "веса и параметры идентичны"],
        ["Точность сравнения",
         "округление до 6 знаков + |Δ| по float64", "округление до 6 знаков + |Δ| по float64",
         "совпадение после округления до 6 знаков: "
         + ("да" if meas["exact_match_after_round6"] else "нет")],
        ["Число кандидатов", str(meas["direct_count"]), str(meas["adapter_count"]),
         "совпадает" if meas["direct_count"] == meas["adapter_count"] else "расхождение"],
        ["Координаты (coordX/Y/Z, мм)", f"{meas['direct_count']}×3 значения",
         f"{meas['adapter_count']}×3 значения",
         "макс. |Δ| по осям: X=%.3g, Y=%.3g, Z=%.3g мм" % (d["coordX"], d["coordY"], d["coordZ"])
         if d else "не измерялось (разная размерность)"],
        ["Диаметр (diameter_mm, мм)", f"{meas['direct_count']} значений",
         f"{meas['adapter_count']} значений",
         ("макс. |Δ| = %.3g мм" % d["diameter_mm"]) if d else "не измерялось"],
        ["Score (probability)", f"{meas['direct_count']} значений",
         f"{meas['adapter_count']} значений",
         ("макс. |Δ| = %.3g" % d["probability"]) if d else "не измерялось"],
        ["Время обработки, с (сохранённый протокол)", f"{s['direct_timing_s']:.3f}",
         f"{s['adapter_timing_s']:.3f}",
         f"разница {abs(s['direct_timing_s'] - s['adapter_timing_s']):.3f} с; числовые отклонения в нём не измерялись"],
        ["Время обработки, с (повторный замер)", f"{meas['direct_timing_s']:.3f}",
         f"{meas['adapter_timing_s']:.3f}",
         f"разница {meas['timing_delta_s']:.3f} с ({100 * meas['timing_delta_s'] / meas['direct_timing_s']:.2f} %)"],
    ]
    with (OUT / "4_4_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter=";").writerows(rows)
    print("Протокол 4.4:", json.dumps(meas, ensure_ascii=False, indent=2))
    print("CSV -> 4_4_comparison.csv")


if __name__ == "__main__":
    write_outputs(run_comparison())
