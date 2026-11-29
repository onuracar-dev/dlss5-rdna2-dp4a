# DLSS 5 Native RDNA 2 (`gfx1031`) v2 — Pre-Quantized INT8 Engine & Live `VK_KHR_pipeline_binary` ISA Bypass Report

**Target Hardware & Software:**
- **GPU:** AMD Radeon RX 6700 XT (Navi 22 / RDNA 2 / `gfx1031`, 40 CUs, 96 MB Infinity Cache, 12 GB GDDR6)
- **OS / Driver / Vulkan:** Windows 11 x64 | AMD Software: Adrenalin Edition 26.11.2 (`driverVersion=0x00800161`) | Vulkan 1.4.315 LLPC
- **Native ISA Compiler (Issue #1):** AMD ROCm 7.13 user-space compiler libraries (`amd_comgr0713.dll`, `hiprtc07013.dll`, `amdhip64_7.dll`, `llvm-objdump.exe`) — standalone open-source repo at **[onuracar-dev/rdna2-pal-isa-bypass](https://github.com/onuracar-dev/rdna2-pal-isa-bypass)**
- **Proprietary Exclusions:** Zero NVIDIA binaries or model weights are included in this repository; local model/reference paths are strictly user-supplied inputs.

---

## 1. Executive Summary

Both **[Issue #2](https://github.com/onuracar-dev/dlss5-rdna2-dp4a/issues/2) (Pre-Quantized INT8 Weights End-to-End Engine)** and **[Issue #1](https://github.com/onuracar-dev/dlss5-rdna2-dp4a/issues/1) (Windows RDNA 2 `gfx1031` Native ISA / Live `VK_KHR_pipeline_binary` Compiler Bypass)** have been implemented, verified, and benchmarked live on the RX 6700 XT:

| Deliverable / Metric | v1 Baseline (FP16 Weight Twins) | **v2 Pre-Quantized INT8 (`v2-prequant/`)** | Target | Delta / Result |
| :--- | :---: | :---: | :---: | :---: |
| **1080p GPU Time (median / min, 77 dispatches)** | `48.758 ms` / `48.440 ms` *(47.15 ms prior)* | **`39.603 ms` / `39.557 ms`** *(mean `39.605 ms`)* | `<= 40.0 ms` | **`-9.155 ms` (-18.8%, `1.231×` vs v1; `-7.55 ms` vs 47.15 ms)** |
| **1080p Profiled Total (3-pass avg, 77 dispatches)** | `49.607 ms` | **`39.613 ms`** | `<= 40.0 ms` | **`-9.994 ms` (-20.1%)** |
| **Witcher 3 1080p GPU Time (median / min)** | — | **`39.603 ms` / `39.565 ms`** *(mean `39.608 ms`)* | `<= 40.0 ms` | **Identical sub-40 ms real-game performance** |
| **1600×900 (900p) GPU Time (median / min)** | `40.40 ms` (v1) | **`30.096 ms` / `30.089 ms`** (**33.2 FPS**) | — | **249.6 MB weight VRAM saved** |
| **1280×720 (720p) GPU Time (median / min)** | `26.34 ms` (v1) | **`20.963 ms` / `20.917 ms`** (**47.7 FPS**) | — | **240.2 MB weight VRAM saved** |
| **Visual Fidelity vs RTX 5090 (1080p)** | `46.53 dB` / SSIM `0.99980` / MAE `0.847` | **`46.45 dB` / SSIM `0.99979` / MAE `0.848`** | `>= 46.40 dB` | **PASS (`+0.05 dB` margin; Delta corr `0.9915`, std `9.08` vs NV `9.11`)** |
| **Weight VRAM Footprint (1080p)** | `400.3 MB` (`133.4` raw + `266.9` FP16 twin) | **`141.8 MB`** (`133.4` INT8 + `8.34` FP16 scales) | ~2× smaller | **SAVED `258.5 MB` (`-64.6%` weight VRAM!)** |
| **Pipeline Verification (62 SPVs: 49 main + 10 temporal + 3 runtime)** | 59 main+temporal | **59 / 59 inspected PASS: `0` CoopMat, `0` scratch spills** | `0` / `0` | **100% native `gfx1031` DP4A, zero spills** |
| **Issue #1: Live `VK_KHR_pipeline_binary` Bypass** | Vulkan LLPC: `112 VGPR`, `24.77 TOPS` | **Spliced PAL ELF (`amd_comgr`): `64 VGPR`, `25.16 TOPS`** | Live load | **Accepted live (`rc=0`), `-43%` VGPR, `0` mismatches, `1.47×` vs ROCm HIP (`17.12 TOPS`)** |

---

## 2. Deliverable 1 (Issue #2) — Pre-Quantized INT8 Engine & 77-Dispatch 1080p Optimization

### 2.1 Architectural & Shader Engineering Highlights

1. **One-Time Load-Time Weight Pre-Quantization (`v2-prequant/src/v2_prequant_host.patch`)**:
   - At model load (`weights-unpack`, taking only `~0.17 s` on CPU), all **150 E4M3 weight matrices (`112.80 MB`)** across every GEMM, Swin (`W_e`, `W_mid`, `W_ct`, `W_qkv`, `W_op`, `W_ds`, `W_ups`), Split-Swin Attention, and Grouped FFN (`ffwd3`) layer are quantized once in-place directly into packed `int8x4` inside the existing `133.4 MB` weight arena using exact per-row/per-block symmetric quantization (`scale = 126.999 / max_abs`, `roundEven`), with compact FP16 dequantization scales (`8.34 MB` at 1080p) stored in the scale twin buffer.
   - Eliminates the `266.9 MB` FP16 weight twin buffer completely (**`400.3 MB → 141.8 MB`, saving `258.5 MB` / `64.6%`**), allowing nearly the entire active working set to reside cleanly in RX 6700 XT's **96 MB Infinity Cache** and eliminating all per-frame FP16→INT8 weight quantization ALU in every compute dispatch.

2. **5-Op Pure Packed `u16vec2` E4M3 Round-to-Nearest-Even (`v2-prequant/shaders/e4m3_emul.glsl`)**:
   - Replaced branchy/FP32 E4M3 emulation (which induced `s_round_mode` stalls on `gfx1031`) with a 5-operation bit-level packed `u16vec2` round-to-nearest-even (`nr_e4m3_round_pair`), verified with **0/63,490 mismatches** across all E4M3 normals (`|x| >= 2^-6` up to `448.0`) and `0` FP ALU instructions. Preserves full RTX 5090 visual fidelity (`46.45 dB`) while shaving `-0.66 ms` across Swin and GEMM epilogues.
   - Note: Skipping E4M3 grid rounding (`NR_QUANT_F16_ONLY`) was tested and rejected — although `0.15 ms` faster, it dropped PSNR to `41.36 dB` because RTX 5090 natively rounds intermediate activations to FP8 E4M3.

3. **128-bit & 64-bit Vectorized LDS Aliasing (`GL_EXT_shared_memory_block`)**:
   - **`gemm1x1_dp4a.comp`**: `ivec4 shA4` / `shB4` views issue `3× ds_read_b128` to feed `32` `v_dot4_i32_i8` per `kk` (`4×` fewer LDS instructions), combined with double-buffered software-pipelined `A(kb+1)` + `B(kb+1)` global prefetch (`wgt_i8x16`) before the 512 DP4As (`gemmproj`: `3.693 → 2.677 ms`; `gemmvqkvnorms`: `2.955 → 2.006 ms`; `gemmproj5`: `0.993 → 0.498 ms`).
   - **`fswin32_dp4a.comp`**: Tight `12,800 B` aliased LDS (`5 WGs/CU`) with `ivec4 shX4/shH4/shQ4/shK4/shP4/shVT4/shV16_4` (`4×` fewer LDS reads for `shV16 → shVT`), `f16vec4 shRes4` (`64-bit ds_read_b64 / ds_write_b64` residual loads/stores), exact per-16 hidden channel scales (2 shuffles, critical for `>= 46.45 dB`), and per-thread `my_q = tid >> 5u` eliminating `q_oob[4]`/`q_tidx[4]` VGPR arrays (`fswinimagepost32`: `6.218 → 4.721 ms`; `fswinimagepreds32nh`: `5.954 → 5.139 ms`; `fswin32nh`: `2.812 → 2.200 ms`).
   - **`fswin_wide_dp4a.comp`**: Upgraded `W_ct` & `W_op` to 64-bit `wgt_i8x8`, `W_qkv` to 128-bit `wgt_i8x16`, `shWmid` to software-pipelined 64-bit `wgt_i8x8`, and replaced `q_oob[4]`/`q_tidx[4]` with subgroup-uniform scalar `my_q = subgroupBroadcastFirst(ty >> 3u)` (constant across both Wave32 and Wave64), dropping `fswin64/128/256` from `133 → 119 VGPR` and slashing `fswin256` from `3.250 → 2.535 ms` and `fswin128` from `2.227 → 1.946 ms`.
   - **`vitattn_dp4a.comp`**: Added `f16vec4 shVtmp4` (`4× ds_read_b64` instead of `16× ds_read_b16` inside the 10-iteration key loop) + uniform tail-chunk guard (`if (j0 + 64u > pc.tokens)`), cutting `vitattn` from `1.288 → 1.022 ms` with `0.00 dB` fidelity impact.
   - **Exact Rounding Discipline**: All 6 shaders use `roundEven(v * (126.999 / s))` instead of `packSnorm4x8` (which lost `-0.07 dB` under LLPC lowering) and retain exact per-16 hidden quantization in Swin FFN blocks (per-32 lost `-0.37 dB` on SiLU outliers).

### 2.2 Live RX 6700 XT Multi-Resolution Benchmark & Fidelity Results

| Benchmark Case | Resolution (Working) | Passes | GPU_TS Mean | **GPU_TS Median** | **GPU_TS Min** | Weight VRAM | Visual Fidelity vs RTX 5090 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1_baseline_1080p` | `1920×1080` (`1920×1152`) | 7 | `48.679 ms` | `48.758 ms` | `48.440 ms` | `400.3 MB` | `46.53 dB` / SSIM `0.99980` / MAE `0.847` |
| **`v2_int8_1080p`** | `1920×1080` (`1920×1152`) | 7 | **`39.605 ms`** | **`39.603 ms`** | **`39.557 ms`** | **`141.8 MB`** (`-258.5 MB`) | **`46.45 dB` / SSIM `0.99979` / MAE `0.848`** *(Delta corr `0.9915`, vs RX 7900 XTX `46.16 dB`)* |
| **`v2_int8_witcher3_1080p`** | `1920×1080` (`1920×1152`) | 5 | **`39.608 ms`** | **`39.603 ms`** | **`39.565 ms`** | **`141.8 MB`** (`-258.5 MB`) | Visual inspection PASS (`in_vs_out=31.35 dB`, 0 artifacts) |
| **`v2_int8_900p`** | `1600×900` (`1600×1024`) | 7 | **`30.103 ms`** | **`30.096 ms`** | **`30.089 ms`** | **`136.9 MB`** (`-249.6 MB`) | `33.2 FPS` native (`in_vs_out=27.75 dB`) |
| **`v2_int8_720p`** | `1280×720` (`1344×768`) | 10 | **`20.951 ms`** | **`20.963 ms`** | **`20.917 ms`** | **`131.7 MB`** (`-240.2 MB`) | `47.7 FPS` native (`in_vs_out=27.48 dB`) |

### 2.3 Per-Kernel 1080p GPU Timestamp Breakdown (77 Dispatches, 3-Pass Profile Average)

| Kernel | Count | v1 Baseline (ms) | **v2 INT8 (ms)** | Delta (ms) | Speedup | Share (v2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fswinimagepreds32nh` | 1 | 5.954 | **5.139** | -0.815 | 1.16× | 13.0% |
| `fswinimagepost32` | 1 | 6.218 | **4.721** | -1.497 | 1.32× | 11.9% |
| `gemmproj` | 15 | 3.693 | **2.677** | -1.016 | 1.38× | 6.8% |
| `fswin256` | 2 | 3.250 | **2.535** | -0.715 | 1.28× | 6.4% |
| `fswin64` | 2 | 2.695 | **2.460** | -0.235 | 1.10× | 6.2% |
| `fswin32nh` | 2 | 2.812 | **2.200** | -0.612 | 1.28× | 5.6% |
| `gemmvact` | 8 | 2.451 | **2.053** | -0.398 | 1.19× | 5.2% |
| `gemmvqkvnorms` | 8 | 2.955 | **2.006** | -0.949 | 1.47× | 5.1% |
| `fswin128` | 2 | 2.227 | **1.946** | -0.281 | 1.14× | 4.9% |
| `fswindsp256` | 1 | 1.902 | **1.508** | -0.394 | 1.26× | 3.8% |
| `fswinfusedup256` | 1 | 1.806 | **1.505** | -0.301 | 1.20× | 3.8% |
| `fswindsp64` | 1 | 1.528 | **1.387** | -0.141 | 1.10× | 3.5% |
| `fswinfusedup64` | 1 | 1.464 | **1.329** | -0.135 | 1.10× | 3.4% |
| `fswindsp32` | 1 | 1.655 | **1.246** | -0.409 | 1.33× | 3.1% |
| `fswinfusedup32` | 1 | 1.524 | **1.236** | -0.288 | 1.23× | 3.1% |
| `fswindsp128` | 1 | 1.279 | **1.123** | -0.156 | 1.14× | 2.8% |
| `fswinfusedup128` | 1 | 1.191 | **1.042** | -0.149 | 1.14× | 2.6% |
| `vitattn` | 8 | 1.288 | **1.022** | -0.266 | 1.26× | 2.6% |
| `ffwd3` | 4 | 1.408 | **0.852** | -0.556 | 1.65× | 2.2% |
| `attn` | 4 | 0.950 | **0.809** | -0.141 | 1.17× | 2.0% |
| `gemmproj5` | 7 | 0.993 | **0.498** | -0.495 | 1.99× | 1.3% |
| `gemmpool` | 1 | 0.109 | **0.103** | -0.006 | 1.06× | 0.3% |
| `gemmprojt` | 1 | 0.112 | **0.084** | -0.028 | 1.33× | 0.2% |
| `gemmnores` | 1 | 0.069 | **0.063** | -0.006 | 1.10× | 0.2% |
| `gemmvqkvs` | 1 | 0.060 | **0.054** | -0.006 | 1.11× | 0.1% |
| `decups` | 1 | 0.015 | **0.012** | -0.003 | 1.25× | 0.0% |
| **TOTAL (77 dispatches)** | **77** | **49.607 ms** | **39.613 ms** | **-9.994 ms** | **1.252×** | **100.0%** |

### 2.4 Complete Pipeline Inspection Table (59 / 59 Inspected Shaders: `0` CoopMat, `0` Scratch Spills)

Verified live via `v2-prequant/src/inspect_pipelines.cpp` with `VK_KHR_pipeline_executable_properties=1`, `VK_AMD_shader_info=1`, and `GL_KHR_cooperative_matrix` explicitly disabled on `VkDevice` creation:

#### Main Pipelines (49 / 49 PASS)
| Shader | VGPR | SGPR | LDS (B) | Scratch | CoopMat | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `g_attn.spv` | 96 | 36 | 9216 | 0 | 0 | OK(AMD) |
| `g_decups.spv` | 20 | 24 | 0 | 0 | 0 | OK(AMD) |
| `g_ffwd3.spv` | 121 | 30 | 17920 | 0 | 0 | OK(AMD) |
| `g_ffwd3w.spv` | 201 | 29 | 31232 | 0 | 0 | OK(AMD) |
| `g_fswin64.spv` / `128` / `256` | 119 | 38 | 16384 / 25088 / 42496 | 0 | 0 | OK(AMD) |
| `g_fswin32.spv` / `32nh` / `32t` / `32nht` | 112 | 28 | 12800 | 0 | 0 | OK(AMD) |
| `g_fswinds64.spv` / `128` / `256` | 110 | 43 | 16384 / 25088 / 42496 | 0 | 0 | OK(AMD) |
| `g_fswinds32.spv` | 112 | 30 | 12800 | 0 | 0 | OK(AMD) |
| `g_fswindsp64.spv` / `128` | 127 | 46 | 16384 / 25088 | 0 | 0 | OK(AMD) |
| `g_fswindsp256.spv` | 129 | 46 | 42496 | 0 | 0 | OK(AMD) |
| `g_fswindsp32.spv` / `32nh` | 112 | 30 | 12800 | 0 | 0 | OK(AMD) |
| `g_fswinfusedup64.spv` / `128` / `256` | 119 | 38 | 16384 / 25088 / 42496 | 0 | 0 | OK(AMD) |
| `g_fswinfusedup32.spv` / `32nh` | 128 | 29 | 12800 | 0 | 0 | OK(AMD) |
| `g_fswinimagepost32.spv` / `_grade` / `_grade_accel` | 112 | 28 | 12800 | 0 | 0 | OK(AMD) |
| `g_fswinimagepreds32.spv` / `32nh` | 128 | 29 | 12800 | 0 | 0 | OK(AMD) |
| `g_gemmnores.spv` / `gemmpool.spv` | 128 | 29 | 26112 / 30720 | 0 | 0 | OK(AMD) |
| `g_gemmproj.spv` / `proj5` / `projc` / `projt` | 128 | 31 | 11264 | 0 | 0 | OK(AMD) |
| `g_gemmprojw.spv` / `gemmvqkvs.spv` | 127 | 31 | 26112 / 11264 | 0 | 0 | OK(AMD) |
| `g_gemmvact.spv` / `vnores` / `vproj` / `vqkv` / `vqkvnorm` | 128 | 29–31 | 43520 | 0 | 0 | OK(AMD) |
| `g_gemmvqkvnorms.spv` | 160 | 29 | 28672 | 0 | 0 | OK(AMD) |
| `g_noisefield.spv` / `repack` / `upsview` | 10–12 | 16–21 | 0 | 0 | 0 | OK(AMD) |
| `g_vitattn.spv` / `vitattnnobda.spv` | 86 | 18 | 12288 | 0 | 0 | OK(AMD) |

#### Temporal Pipelines (10 / 10 PASS)
| Shader | VGPR | SGPR | LDS (B) | Scratch | CoopMat | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `motion_luma.spv` / `motion_estimate.spv` | 56 / 85 | 16 / 31 | 0 | 0 | 0 | OK(AMD) |
| `temporal_pre_fp32.spv` / `temporal_pre_fp32nh.spv` | 128 | 40 | 12800 | 0 | 0 | OK(AMD) |
| `temporal_post_fp32.spv` / `h16` | 128 | 48 | 12800 | 0 | 0 | OK(AMD) |
| `temporal_post_fp32_grade.spv` / `_grade_accel` / `h16_grade` / `h16_grade_accel` | 112 | 48 | 12800 | 0 | 0 | OK(AMD) |

---

## 3. Deliverable 2 (Issue #1) — Windows RDNA 2 (`gfx1031`) Native ISA & Live `VK_KHR_pipeline_binary` Bypass

Full standalone open-source implementation, PAL ELF parser/splicer, hand-written `gfx1031` assembly, and pre-built Windows x64 benchmark release are published in **[onuracar-dev/rdna2-pal-isa-bypass](https://github.com/onuracar-dev/rdna2-pal-isa-bypass)**.

### 3.1 Adrenalin 26.11.2 Capability & PAL ABI Probe
- Confirmed live on RX 6700 XT:
  - `VK_KHR_pipeline_binary = 1`
  - `VK_KHR_maintenance5 = 1`
  - `VK_KHR_pipeline_executable_properties = 1`
  - `VK_AMD_shader_info = 1`
- Decoded Adrenalin 26.11.2's PAL AMDGPU ELF64 binary format:
  - `e_machine = EM_AMDGPU (0xE0)`, `e_flags = 0x00000937` (`EF_AMDGPU_MACH_AMDGCN_GFX1031 = 0x37`)
  - `.note` section uses `amdpal.version = [3, 6]` MessagePack metadata with **integer register keys** (`0x2e42` = `COMPUTE_PGM_RSRC1`, `0x2e43` = `COMPUTE_PGM_RSRC2`, `0x2e44` = `COMPUTE_NUM_THREAD_X`, etc.)
  - Descriptor Set 0 buffer SRDs reside at `s[set0_sgpr] + binding * 0x10` (for the dummy template ELF: `set0_sgpr = s2`, `user_sgprs = 3`).

### 3.2 3-Way `gfx1031` ISA Schedule Comparison

Compiled/assembled the hot DLSS 5 INT8 DP4A GEMM (`32×128` tile, `K=64` tiled) via three independent toolchains and inspected the exact `gfx1031` disassembly:

| Backend / Compiler | Total Instructions | DP4A Encoding | `ds_read` Ops | `s_waitcnt` Ops | **DP4A / `s_waitcnt`** | VGPRs | Scratch |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Vulkan LLPC** (`g_gemmproj.spv`) | 1,411 | 256× 8-byte `v_dot4_i32_i8 ... clamp` | 85 | 103 | `2.49` | 112–128 | 0 |
| **ROCm 7.13 `hiprtc`** (`gemm_dp4a_gfx1031.hsaco`) | 535 | 256× 4-byte `v_dot4c_i32_i8` | 32 (`ds_read_b128`) | 26 | `9.85` | 64 | 0 |
| **Hand-Written `gfx1031` PAL ISA (`amd_comgr`)** | **429 (`2,060 B`)** | **256× 4-byte `v_dot4c_i32_i8`** | **32 (`ds_read_b128`)** | **22** | **`11.64` (4.67× vs LLPC!)** | **64 (`-43%`)** | **0** |

### 3.3 Live `VK_KHR_pipeline_binary` PAL ELF Splice Proof & 4-Way RX 6700 XT Benchmark

1. **Sentinel Proof Against Driver Fallback**:
   - Compiled `template_dummy.comp` (whose SPIR-V unconditionally writes `0xDEADBEEF` to the output buffer; `3 VGPR`, `0 B` LDS) and captured its live PAL ELF (`9,468 B`).
   - Verified `template_dummy.spv` live on RX 6700 XT outputs **`128/128 == 0xDEADBEEF`**.
   - Spliced our hand-written `amd_comgr`-assembled `dp4a_gemm_native_gfx1031.s` (`2,060 B`) into the captured PAL ELF via `pal_splice_gfx1031.py` (patching `.text`, `_amdgpu_cs_main`, `.vgpr_count=64`, `.sgpr_count=48`, `.lds_size=12288`, `.scratch_en=False`, `.wgp_mode=0|1`, `.checksum_value`, `.internal_pipeline_hash`).
   - Loaded both CU mode (`wgp_mode=0`) and WGP mode (`wgp_mode=1`) ELFs live via `vkCreatePipelineBinariesKHR` + `vkCreateComputePipelines`:
     - **`vkCreatePipelineBinariesKHR rc=0` | `vkCreateComputePipelines rc=0` (ACCEPTED LIVE BY ADRENALIN 26.11.2!)**
     - Verified via `VK_AMD_shader_info`: **`64 VGPR`** (vs LLPC `112 VGPR`, **-43% VGPRs**), `12,288 B` LDS, `0` Scratch!
     - Executed live on RX 6700 XT: **`0` mismatches vs CPU reference (`0xDEADBEEF=0`)** — proving Adrenalin executed our custom `amd_comgr`-assembled `gfx1031` machine code directly through Vulkan!

2. **4-Way Head-to-Head RX 6700 XT Benchmark (`BATCH=16` dispatches/submit for full 2.5+ GHz boost clock)**:

| DLSS 5 ViT GEMM Shape | Vulkan LLPC (`112 VGPR`) | ROCm 7.13 HIP (`hsaco`, WGP) | **Spliced PAL ISA CU (`wgp_mode=0`, `64 VGPR`)** | Spliced PAL ISA WGP (`wgp_mode=1`, `64 VGPR`) |
| :--- | :---: | :---: | :---: | :---: |
| **QKV/Proj (`640×1024×1024`, 1.342 GOPs)** | `0.0561 ms` med (`0.0550` min) / `23.92 TOPS` | `0.0795 ms` med / `16.89 TOPS` (`0.71×`) | **`0.0558 ms` med (`0.0545` min) / `24.04 TOPS` (`1.01×` LLPC, `1.42×` HIP!)** | `0.0693 ms` med / `19.36 TOPS` |
| **FFN Down (`640×1024×4096`, 5.369 GOPs)** | `0.2167 ms` med (`0.2145` min) / `24.77 TOPS` | `0.3135 ms` med / `17.12 TOPS` (`0.69×`) | **`0.2134 ms` med (`0.2113` min) / `25.16 TOPS` (`1.02×` LLPC, `1.47×` HIP!)** | `0.2769 ms` med / `19.39 TOPS` |
| **Correctness (`0xDEADBEEF` / Mismatches)** | `0 mismatches` | `0 mismatches` | **`0 mismatches (0xDEADBEEF=0)`** | **`0 mismatches (0xDEADBEEF=0)`** |

3. **Key `gfx1031` Microarchitecture Finding (CU Mode vs WGP Mode)**:
   - Toggling a single metadata bit (`.wgp_mode=0` vs `.wgp_mode=1`) on the exact same `2,060 B` machine code proves live that **WGP mode** (used by default in ROCm HSA runtime) drops this 12 KB LDS DP4A GEMM from **`25.16 TOPS → 19.39 TOPS` (-23%)** due to shared WGP LDS bank/arbitration contention across dual CUs. Vulkan/PAL CU mode (`wgp_mode=0`) unlocks full per-CU LDS throughput and beats ROCm HIP by **`1.47×`**!

---

## 4. Visual Verification

Both 1080p outputs were inspected at full resolution and verified free of NaNs, seam lines, color shifts, or quantization artifacts:

- **50/50 Split — Left: NVIDIA RTX 5090 Ground Truth | Right: RX 6700 XT v2 Pre-Quantized INT8 (`39.60 ms`, `46.45 dB`, SSIM `0.99979`)**:
  ![RTX 5090 vs RX 6700 XT v2 INT8 Split](images/06_v2_int8_vs_rtx5090_split.png)
- **The Witcher 3 1080p Real-Game Frame (`39.60 ms`, `141.8 MB` weight VRAM)**:
  ![Witcher 3 1080p RX 6700 XT v2 INT8](images/07_v2_witcher3_1080p.png)
