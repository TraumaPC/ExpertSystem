"""Targeted tests for added desktop features (selection, theme, fullscreen)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
for p in (str(ROOT), str(WORKSPACE / "DeepLung")):
    if p not in sys.path:
        sys.path.insert(0, p)

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from app.core.mhd import (
    AmbiguousMhdForDataError,
    MissingMhdForDataError,
    resolve_ct_selection,
)
from app.core.preprocess import prepare_case
from app.ui import desktop_app as da
from app.ui.desktop_app import DesktopWindow

LUNA_SUBSET9 = WORKSPACE / "luna" / "subset9"
SAMPLE_MHD = next(LUNA_SUBSET9.glob("*.mhd"))
TMP = Path(r"C:\Users\peace\AppData\Local\Temp\opencode\es_tests2")
TMP.mkdir(parents=True, exist_ok=True)

failures = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "OK  " if cond else "FAIL"
    print(f"{status} {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        failures.append(name + (f": {detail}" if detail else ""))


def test_raw_zraw_resolution() -> None:
    hdr = resolve_ct_selection(SAMPLE_MHD.with_suffix(".raw"))
    check("raw resolves to mhd", hdr.mhd_path == SAMPLE_MHD, str(hdr.mhd_path))

    orphan = TMP / "orphan2" / "x.raw"
    orphan.parent.mkdir(exist_ok=True)
    orphan.write_bytes(b"raw")
    try:
        resolve_ct_selection(orphan)
        check("orphan raw errors", False, "no exception")
    except MissingMhdForDataError as e:
        check("orphan raw errors", "заголовок .mhd" in str(e).lower() and "x.raw" in str(e), str(e))

    amb = TMP / "amb2"
    amb.mkdir(exist_ok=True)
    raw = amb / SAMPLE_MHD.with_suffix(".raw").name
    raw.write_bytes(SAMPLE_MHD.with_suffix(".raw").read_bytes()[:128])
    txt = SAMPLE_MHD.read_text(encoding="utf-8")
    for n in ("a.mhd", "b.mhd"):
        (amb / n).write_text(txt, encoding="utf-8")
    try:
        resolve_ct_selection(raw)
        check("ambiguous mhd errors", False, "no exception")
    except AmbiguousMhdForDataError as e:
        check("ambiguous mhd errors", "несколько" in str(e).lower() and "вручную" in str(e).lower(), str(e))

    chosen = resolve_ct_selection(raw, selected_mhd=amb / "b.mhd")
    check("manual mhd choice works", chosen.mhd_path.name == "b.mhd")

    # zraw selection resolves header (will fail to read compressed if data missing but header resolution is the point)
    zdir = TMP / "zcase"
    zdir.mkdir(exist_ok=True)
    (zdir / "scan.zraw").write_bytes(b"\x00")
    (zdir / "scan.mhd").write_text(
        "ObjectType = Image\nNDims = 3\nDimSize = 1 1 1\nElementType = MET_SHORT\nElementSpacing = 1 1 1\nElementDataFile = scan.zraw\n",
        encoding="utf-8",
    )
    zhdr = resolve_ct_selection(zdir / "scan.zraw")
    check("zraw resolves to mhd", zhdr.mhd_path.name == "scan.mhd")


def test_theme_and_banner() -> None:
    os.environ.pop("QT_QPA_PLATFORM", None)
    app = QApplication.instance() or QApplication([])
    old_org, old_app = da.SETTINGS_ORG, da.SETTINGS_APP
    da.SETTINGS_ORG, da.SETTINGS_APP = "ExpertSystemTest", "ThemeTest"
    QSettings(da.SETTINGS_ORG, da.SETTINGS_APP).clear()
    try:
        w = DesktopWindow()
        w.show(); app.processEvents()
        check("default theme light", w._theme_name == "light")
        check("banner visible", w.banner_frame.isVisible())
        w.btn_close_banner.click(); app.processEvents()
        check("banner closes for session", not w.banner_frame.isVisible())
        w._apply_theme("dark"); app.processEvents()
        check("theme switched to dark", w._theme_name == "dark")
        check("theme persisted", QSettings(da.SETTINGS_ORG, da.SETTINGS_APP).value("theme") == "dark")
        w.close()

        w2 = DesktopWindow()
        check("theme restored on restart", w2._theme_name == "dark")
        w2.close()
    finally:
        QSettings(da.SETTINGS_ORG, da.SETTINGS_APP).clear()
        da.SETTINGS_ORG, da.SETTINGS_APP = old_org, old_app


def test_fullscreen_and_markers() -> None:
    app = QApplication.instance() or QApplication([])
    old_org, old_app = da.SETTINGS_ORG, da.SETTINGS_APP
    da.SETTINGS_ORG, da.SETTINGS_APP = "ExpertSystemTest", "FsTest"
    QSettings(da.SETTINGS_ORG, da.SETTINGS_APP).clear()
    try:
        w = DesktopWindow()
        w.show(); app.processEvents()
        # load a real small-ish mhd via prepare_case? too heavy; fake the state
        image = sitk.ReadImage(str(SAMPLE_MHD))
        vol = sitk.GetArrayFromImage(image)
        # minimal fake case/meta
        class Case:
            case_id = "t"
            source_path = str(SAMPLE_MHD)
            source_format = "MetaImage (.mhd)"
            meta = {
                "origin": np.array(list(reversed(image.GetOrigin()))),
                "spacing": np.array(list(reversed(image.GetSpacing()))),
                "direction": np.array(image.GetDirection()).reshape(3, 3)[::-1, ::-1],
                "isflip": False,
                "original_shape": np.array(vol.shape),
                "resolved_mhd_path": str(SAMPLE_MHD),
                "segmentation": {"fallback": False},
            }
        w._case = Case()
        w._image = image
        w._volume_zyx = vol
        w._detections = pd.DataFrame([{
            "candidate_id": "c1", "review_status": "pending", "score": 0.8, "diameter_mm": 6.0,
            "physician_diameter_mm": 6.0, "physician_comment": "",
            "coordZ": float(list(reversed(image.GetOrigin()))[0] + vol.shape[0]//2 * list(reversed(image.GetSpacing()))[0]),
            "coordY": float(list(reversed(image.GetOrigin()))[1] + vol.shape[1]//2 * list(reversed(image.GetSpacing()))[1]),
            "coordX": float(list(reversed(image.GetOrigin()))[2] + vol.shape[2]//2 * list(reversed(image.GetSpacing()))[2]),
        }])
        w._reset_plane_and_slice()
        w._render_view()
        app.processEvents()

        w._open_fullscreen_viewer(); app.processEvents()
        fs = w._fullscreen_dialog
        check("fullscreen opens", fs is not None and fs.isVisible())
        check("fullscreen has controls", hasattr(fs, 'btn_toggle_markers') and hasattr(fs, 'slice_slider'))

        # change state in fullscreen
        fs.spin_width.setValue(1500)
        fs.spin_level.setValue(-450)
        fs._on_window_changed(); app.processEvents()
        check("window controls sync", w.spin_width.value() == 1500 and w.spin_level.value() == -450)

        # hide markers
        fs.btn_toggle_markers.click(); app.processEvents()
        check("markers hidden", w._show_markers is False)
        check("ticks preserved when markers hidden", len(w.slice_slider._candidate_slices) > 0)
        fs.btn_toggle_markers.click(); app.processEvents()
        check("markers restored", w._show_markers is True)

        # candidate jump in fullscreen
        fs._on_candidate_clicked(0, 0); app.processEvents()
        check("candidate selection works", w._current_candidate_id == "c1")

        # state preserved on close
        state = (w._plane, w._slice_index, w.spin_width.value(), w.spin_level.value(), w._show_markers)
        fs.close(); app.processEvents()
        check("state preserved after close", (w._plane, w._slice_index, w.spin_width.value(), w.spin_level.value(), w._show_markers) == state)
        check("dialog cleared", w._fullscreen_dialog is None)
        w.close()
    finally:
        QSettings(da.SETTINGS_ORG, da.SETTINGS_APP).clear()
        da.SETTINGS_ORG, da.SETTINGS_APP = old_org, old_app


def main() -> int:
    test_raw_zraw_resolution()
    test_theme_and_banner()
    test_fullscreen_and_markers()
    print(f"\nChecks: {7 + 6 + 10}, Failures: {len(failures)}")
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
