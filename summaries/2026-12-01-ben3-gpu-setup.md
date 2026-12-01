# Session summary — BEN3 on the Strix Halo GPU (2026-12-01)

Goal: run [PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3) background removal on the local GPU, then reach real-time speed.

## Hardware / environment

- GPU: AMD Radeon 8060S iGPU (Strix Halo, Ryzen AI MAX+ 395), arch **gfx1151**. Its memory is shared with the CPU, and it also drives the desktop.
- Kernel `7.3.5+deb14-amd64`. System ROCm is in `/opt/rocm`, but the pip wheels bring their own ROCm, so its version doesn't matter.
- Project venv: `.venv` (Python 3.14.10). `ben3 0.1.0` is installed from GitHub.

## Problems found and fixes

### 1. Original crash: wrong PyTorch build
- The venv had `torch 2.9.1+rocm6.3`, whose `torch.cuda.get_arch_list()` doesn't include gfx1151. Every GPU kernel failed with `hipErrorInvalidDeviceFunction`, and the earlier attempts left ~6.3 GB of core dumps.
- **Fix:** upgraded to the official PyTorch ROCm wheels, first `rocm7.2` (torch 2.14.1) and then **`rocm10.0`**:
  ```bash
  uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/rocm10.0 --upgrade torch torchvision
  ```
  Result: `torch 2.15.0+rocm10.0`, `torchvision 0.29.2+rocm10.0`, `triton-rocm 3.9.0`, with ROCm in split packages (`rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1151`, …). `torch.version.hip` reports 7.15.
- Removed a leftover `pytorch-triton-rocm 3.5.1` that conflicted with `triton-rocm` (both install into `triton/`), then reinstalled `triton-rocm`.
- No PyTorch wheels exist for "ROCm 10.2": `rocm10.2`, `rocm8.0` and `rocm7.3` return 403. AMD also publishes gfx1151-specific wheels at `repo.amd.com/rocm/whl/gfx1151/` (ROCm 7.11–7.14), which we didn't use.

### 2. GPU hang → desktop logout (07:55)
- A run at 1024px, batch 4 (on rocm7.2) caused `ring gfx_0.0.0 timeout` for Firefox and then Xorg, which escalated to a **MODE2 GPU reset**. That killed Xorg and logged the user out.
- Cause: on an iGPU, a long compute job keeps the display's graphics work waiting until the driver's ~10 s watchdog fires. It isn't a memory problem: peak VRAM at 512px is only 0.48 GiB.
- Mitigations:
  - keep each GPU job short (512px, batch 1)
  - set `MIOPEN_FIND_MODE=FAST`
  - optionally add the kernel parameter `amdgpu.lockup_timeout=30000` (needs a reboot)
  - log out of the desktop entirely for risky runs. A text console only lowers the risk; Xorg can still crash.
- Deleted the three core dumps (`core.1194119`, `core.1194224`, `core.1201002`).

## Test script

`ben3-test/gpu_safe_test.py` runs five stages, each heavier than the last, and stops at the first failure. Usage: `gpu_safe_test.py [start] [end]`.

| Stage | Size | Batch | Frames | Result |
|---|---|---|---|---|
| 1 | 512 | 1 | 4 | ✅ 2.9 s (includes setup), 0.48 GiB |
| 2 | 512 | 1 | 80 | ✅ 4.4 s, **18.4 fps** end-to-end |
| 3 | 1024 | 1 | 8 | not run (possible hang risk) |
| 4 | 1024 | 1 | 80 | not run |
| 5 | 1024 | 4 | 80 | not run (same settings as the run that hung) |

The outputs `gpu_stage1_512px_b1.mp4` and `gpu_stage2_512px_b1.mp4` are in `ben3-test/`. The mask quality checked by eye was clean, including the hoodie and hair edges.

Harmless warnings: no MIOpen kernel database for gfx1151 (`gfx1151_20.HIP.fdb.txt`), a note that `xnack` isn't supported, and a `sys.prefix` warning when the venv is run through a `../.venv` path.

## Performance (512px unless noted, batch 1, test clip 384×512 @ 30 fps)

| Step | Time per frame |
|---|---|
| decode (OpenCV) | 0.3 ms |
| Lanczos resize | 1.8 ms |
| composite (numpy float32) | 1.4 ms |
| model, eager @ 512 | 35.5–36.4 ms (≈ 27–28 fps) |
| model, eager @ 448 | 30.0 ms (33 fps) |
| model, eager @ 384 | 25.2 ms (40 fps) |
| **model, `torch.compile` (default) @ 512** | **27.1 ms (37 fps)** |

- In eager mode the CPU is the limit: queuing a frame's ~508 kernels and ~140 autocast casts takes 25 ms. `torch.compile` cuts that to 3.1 ms.
- `segment_video` runs every step one after another, which is why the whole pipeline reaches only 18 fps.
- `max-autotune-no-cudagraphs` compile didn't finish within 15 minutes, so it's not worth using.
- No GPU resets happened in any 512px run or benchmark.

## Open items / next steps

1. **The user needs to choose:** a live webcam pipeline (webcam in, preview window and/or v4l2loopback virtual camera, batch 1), fast offline processing of video files, or both.
2. Build the chosen pipeline with `torch.compile`, decoding, inference and encoding running in parallel, and compositing done on the GPU. Target: 30 fps at 512px.
3. Check that the compiled model's masks match the eager model's.
4. Optional: try 1024px (stage 3) only after setting `amdgpu.lockup_timeout` or with the user logged out of the desktop.

Scratch benchmark scripts used this session (temporary, may be cleared): `bench.py`, `prof.py`, `compile_bench.py` in the session scratchpad.
