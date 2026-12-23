"""Точка входа десктопного приложения (PySide6, отдельное окно Windows)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from app.ui.desktop_app import DesktopWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Модуль экспертной системы")
    app.setStyle("Fusion")
    window = DesktopWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
