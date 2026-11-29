# v2 Pre-Quantized INT8 RDNA 2 (`gfx1031`) Engine (Issue #2)

Hoists all **150 E4M3 weight matrices (`112.80 MB`)** from per-frame shader FP16→INT8 quantization to a **one-time load-time pack** (`~0.17 s` on CPU), shrinking 1080p weight VRAM from **`400.3 MB → 141.8 MB` (`-258.5 MB` / `-64.6%`)** and accelerating native 1080p RX 6700 XT inference from **`48.76 ms → 39.60 ms` (`-9.16 ms` / `-18.8%`)** at **`46.45 dB` PSNR vs NVIDIA RTX 5090** with **zero `GL_KHR_cooperative_matrix`** and **zero scratch spills** across all 62 SPIR-V pipelines.

## Contents

- `shaders/` — All 7 v2 Pre-Quantized INT8 DP4A compute shaders & headers:
  - `e4m3_emul.glsl` — 5-op bit-level packed `u16vec2` E4M3 round-to-nearest-even (`0/63,490` mismatches across all E4M3 normals)
  - `gemm1x1_dp4a.comp` — 128-bit `ivec4` aliased LDS (`3× ds_read_b128` per 32 DP4As) + software-pipelined `wgt_i8x16` global prefetch
  - `fswin32_dp4a.comp` — `12,800 B` aliased LDS (`5 WGs/CU`), `ivec4`/`f16vec4` vectorized LDS, per-16 hidden scales, scalar `my_q = tid >> 5u`
  - `fswin_wide_dp4a.comp` — `wgt_i8x16` QKV, `wgt_i8x8` CT/OP/mid, `subgroupBroadcastFirst` scalar `my_q` (`133 → 119 VGPR`)
  - `attn_dp4a.comp` — Split-Swin DP4A attention reading pre-quantized INT8 weights
  - `vitattn_dp4a.comp` — Vectorized `f16vec4 shVtmp4` (`4× ds_read_b64`) + uniform tail-chunk guard
  - `ffwd3_dp4a.comp` — Grouped FFN DP4A kernel reading pre-quantized INT8 weights
- `src/` — Host patch & standalone verification tools:
  - `v2_prequant_host.patch` — Clean unified diff against `TheAutomatic/DLSSNR-AMD` (`010-dev` + `patches/dlssnr-amd-rdna2-windows.patch`) implementing load-time `int8x4` weight packing + compact FP16 scale twin allocation (triggered automatically when `dlssnr-amd/shaders/int8-weights.txt` contains `1`)
  - `inspect_pipelines.cpp` — Verifies `0` CoopMat, `0` scratch spills, VGPR/SGPR/LDS via `VK_KHR_pipeline_executable_properties` & `VK_AMD_shader_info`
  - `bench_v2.cpp` — Anti-TDR live GPU timestamp benchmark & per-dispatch 77-step profiler
- `build_v2.py` — Compiles all 62 SPIR-V shaders (49 main + 10 temporal + 3 runtime) + `inspect_pipelines.exe` + `bench_v2.exe`
- `eval_v2.py` — Runs multi-res benchmarks & computes exact PSNR / SSIM / MAE / Delta Correlation vs reference frames

## Build & Verify

```powershell
# 1. Clone upstream DLSSNR-AMD and apply BOTH the v1 RDNA 2 patch and the v2 Pre-Quantized INT8 patch
git clone -b 010-dev https://github.com/TheAutomatic/DLSSNR-AMD.git
git -C DLSSNR-AMD apply ..\patches\dlssnr-amd-rdna2-windows.patch
git -C DLSSNR-AMD apply ..\v2-prequant\src\v2_prequant_host.patch

# 2. Build all 62 v2 SPIR-V shaders + inspect_pipelines.exe + bench_v2.exe (CPU-only)
$env:DLSSNR_AMD_DIR = (Resolve-Path .\DLSSNR-AMD).Path
python v2-prequant\build_v2.py

# 3. Verify 59/59 main + temporal pipelines: 0 CoopMat, 0 scratch spills
.\v2-prequant\build\inspect_pipelines.exe .\v2-prequant\dist\dlssnr-amd\shaders
.\v2-prequant\build\inspect_pipelines.exe .\v2-prequant\dist\dlssnr-amd\shaders\temporal

# 4. Run live GPU benchmark (requires your own extracted CC_SMALL_FP8.bin via NR_V2_MODEL_DIR or dist/dlssnr-amd/)
$env:NR_V2_MODEL_DIR = "<dir-containing-CC_SMALL_FP8.bin>"
python v2-prequant\eval_v2.py --input <1920x1080.png> --ref-nv <1920x1080_nvidia.png> --mode full
```

See the full engineering report in [docs/V2_OPTIMIZATION_AND_ISA_REPORT.md](../docs/V2_OPTIMIZATION_AND_ISA_REPORT.md).
