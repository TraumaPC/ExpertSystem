"""Выполнение анализа КТ в отдельном потоке (без зависания интерфейса)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from .config import DEFAULT_INFERENCE
from .deeplung_runner import load_deeplung, run_inference
from .preprocess import prepare_case


class AnalysisWorker(QThread):
    """Однократный запуск предобработки и инференса DeepLung DPN-26.

    Повторный параллельный запуск не предусмотрен: интерфейс отключает кнопки
    на время работы потока. Отмена не реализована, поэтому кнопки отмены нет.
    """

    progress = Signal(str, int)  # сообщение, процент (0..100)
    finished_ok = Signal(object, object, object, object)  # case, detections, run_info, artifacts_meta
    failed = Signal(str)

    def __init__(
        self,
        source_path: str | Path,
        inference_params: dict[str, Any],
        device: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source_path = Path(source_path)
        self.inference_params = dict(inference_params)
        self.device = device

    def run(self) -> None:
        try:
            self.progress.emit("Загрузка модели DeepLung DPN-26…", 10)
            artifacts = load_deeplung(device=self.device)

            self.progress.emit("Чтение и предобработка КТ…", 30)
            case = prepare_case(self.source_path)

            seg = (case.meta.get("segmentation") or {})
            if seg.get("fallback"):
                self.progress.emit(
                    "Предобработка: официальная маска лёгких не найдена, использована резервная сегментация.", 45
                )
            else:
                self.progress.emit("Предобработка КТ завершена.", 45)

            self.progress.emit("Инференс DPN-26 (может занять 1–3 минуты на ЦП)…", 60)
            params = {**DEFAULT_INFERENCE, **self.inference_params}
            detections, run_info = run_inference(
                artifacts,
                case.meta,
                side_len=int(params["side_len"]),
                margin=int(params["margin"]),
                det_thresh=float(params["det_thresh"]),
                nms_threshold=float(params["nms_threshold"]),
                min_diameter=float(params["min_diameter"]),
                max_candidates=int(params["max_candidates"]) if params.get("max_candidates") else None,
                batch_size=int(params["batch_size"]),
                amp=bool(params["amp"]),
            )
            self.progress.emit("Анализ завершён.", 100)
            self.finished_ok.emit(case, detections, run_info, artifacts.checkpoint_meta)
        except Exception as exc:  # noqa: BLE001 - сообщаем пользователю понятную ошибку
            self.failed.emit(f"{type(exc).__name__}: {exc}")
