"""Staged BEN3 GPU test for Strix Halo (gfx1151).

Run from a text console (Ctrl+Alt+F3), not from inside the desktop session,
so a GPU reset cannot take down Xorg:

    cd ~/projects/talking-head-physic-presentation/ben3-test
    MIOPEN_FIND_MODE=FAST ../.venv/bin/python gpu_safe_test.py

Each stage is heavier than the last; it stops at the first failure.
Pass a stage number to start later, e.g. `... gpu_safe_test.py 3`.
"""
import os
import sys
import time
from pathlib import Path

import torch
from ben3 import BEN3

HERE = Path(__file__).resolve().parent
SRC = HERE / "test_webcam_head.mp4"  # 384x512, 80 frames

# (image_size, batch, max_frames)
STAGES = [
    (512, 1, 4),     # 1: tiny - proves kernels run at all
    (512, 1, 80),    # 2: full clip at low res
    (1024, 1, 8),    # 3: model's native resolution, a few frames
    (1024, 1, 80),   # 4: full clip at native res
    (1024, 4, 80),   # 5: batched, like the original attempt that hung
]


def main() -> None:
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    end = int(sys.argv[2]) if len(sys.argv) > 2 else len(STAGES)
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}", flush=True)

    model = None
    for i, (size, batch, frames) in enumerate(STAGES, 1):
        if i < start or i > end:
            continue
        if model is None or model.image_size != size:
            model = BEN3.from_pretrained("PramaLLC/BEN3", device="cuda", image_size=size)
        out = HERE / f"gpu_stage{i}_{size}px_b{batch}.mp4"
        print(f"\n== stage {i}: {size}px, batch={batch}, {frames} frames ==", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        model.segment_video(
            str(SRC), output_path=str(out), batch=batch,
            max_frames=frames, rgb_value=(0, 255, 0), add_audio=False,
        )
        torch.cuda.synchronize()
        dt = time.time() - t
        print(f"\nstage {i} OK: {dt:.1f}s ({frames / dt:.2f} fps), "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB -> {out.name}",
              flush=True)


if __name__ == "__main__":
    main()
