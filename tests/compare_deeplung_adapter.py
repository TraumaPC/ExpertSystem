"""Compare ExpertSystem DeepLung adapter output with direct DeepLung inference."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEEPLUNG = WORKSPACE / "DeepLung"
for p in [str(ROOT), str(DEEPLUNG)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.deeplung_runner import load_deeplung, run_inference
from deeplung.inference import load_volume_metadata, predict_volume
from deeplung.utils.config import load_config


def main():
    seriesuid = "1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860"
    preprocessed_dir = DEEPLUNG / "data" / "preprocessed_smoke"
    if not (preprocessed_dir / f"{seriesuid}_clean.npy").exists():
        # fallback: pick first available
        files = sorted(preprocessed_dir.glob("*_clean.npy"))
        if not files:
            raise SystemExit("No preprocessed smoke volumes found")
        seriesuid = files[0].name.replace("_clean.npy", "")

    meta = load_volume_metadata(str(preprocessed_dir), seriesuid)
    artifacts = load_deeplung(device="cpu")
    # direct
    direct_df, direct_timing = predict_volume(
        artifacts.net,
        artifacts.get_pbb,
        artifacts.model_config,
        meta,
        artifacts.device,
        side_len=144,
        margin=32,
        batch_size=1,
        amp=False,
        det_thresh=-1.5,
        nms_threshold=0.1,
        min_diameter=3.0,
        max_candidates=None,
    )
    adapter_df, adapter_info = run_inference(
        artifacts,
        meta,
        side_len=144,
        margin=32,
        det_thresh=-1.5,
        nms_threshold=0.1,
        min_diameter=3.0,
        max_candidates=None,
        batch_size=1,
        amp=False,
    )

    cols = ["coordX", "coordY", "coordZ", "probability", "diameter_mm"]
    direct = direct_df[cols].round(6).reset_index(drop=True) if len(direct_df) else pd.DataFrame(columns=cols)
    adapter = adapter_df[cols].round(6).reset_index(drop=True) if len(adapter_df) else pd.DataFrame(columns=cols)

    same = direct.equals(adapter)
    print("seriesuid:", seriesuid)
    print("direct_count:", len(direct))
    print("adapter_count:", len(adapter))
    print("exact_match_after_round6:", same)
    if not same:
        print("direct_head:\n", direct.head().to_string(index=False))
        print("adapter_head:\n", adapter.head().to_string(index=False))
    print("direct_timing_s:", direct_timing.get("inference_seconds"))
    print("adapter_timing_s:", (adapter_info.get("timing") or {}).get("inference_seconds"))


if __name__ == "__main__":
    main()
