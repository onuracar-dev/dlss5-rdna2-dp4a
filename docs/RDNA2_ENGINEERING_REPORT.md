# RDNA 2 (RX 6700 XT) 100% INT8 DP4A DLSS 5 Engineering Report

**Target Hardware:** AMD Radeon RX 6700 XT (Navi 22 / `gfx1031`, 40 CUs, 12 GB GDDR6, 96 MB Infinity Cache)  
**Driver & OS:** Windows 11 64-bit, AMD Adrenalin 26.11.2 (Vulkan 1.4.315 LLPC)  
**Network:** `CC_SMALL_FP8` (31 blocks, 77 GPU dispatches per frame)

---

## 1. Why Stock RDNA 3/4 Backends Fail on RDNA 2

AMD RDNA 2 (`gfx103x`) has **no hardware matrix-multiply units** (no `v_wmma` like RDNA 3, no FP8 WMMA like RDNA 4, no Tensor Cores). When AMD's Windows LLPC compiler lowers `GL_KHR_cooperative_matrix` on RDNA 2:
- Single Swin shaders take **5–7 minutes** to compile and spill heavily to scratch memory.
- Native 1080p frame time collapses to **`7,494.2 ms`** (~0.13 FPS) with broken delta precision (`28.76 dB`).

However, RDNA 2 *does* have one underutilized high-throughput compute instruction: **`v_dot4_i32_i8` (INT8 DP4A)** via `GL_EXT_integer_dot_product` (`dotPacked4x8AccSatEXT`), delivering **4× INT8 MACs/clock/lane (~53 TOPS peak on RX 6700 XT)** alongside a **96 MB Infinity Cache**.

---

## 2. Six-Kernel 100% Native INT8 DP4A Architecture

We replaced **every matrix-multiply kernel in the entire 77-dispatch graph** with six dedicated Wave32-friendly RDNA 2 DP4A compute shaders (`shaders/rdna2_dp4a/`), requiring **zero `GL_KHR_cooperative_matrix`** and **zero scratch memory** across all 49 network + 10 temporal pipelines:

| Kernel File | Covered Dispatches | Peak LDS | VGPRs | Scratch | Cold Compile |
|---|---|---:|---:|---:|---:|
| `gemm1x1_dp4a.comp` | All 14 `gemm*` variants (`gemmproj`, `gemmvact`, `gemmvqkvnorms`, `gemmpool`, etc.) | 22–44 KB | 77–112 | `0` | `102–193 ms` |
| `ffwd3_dp4a.comp` | `ffwd3`, `ffwd3w` (C=512 grouped 3-stage FFN) | 18–31 KB | 118–201 | `0` | `1.0–2.3 s` |
| `attn_dp4a.comp` | `attn` (C=512 16-head Split-Swin QKV + Softmax) | `9.2 KB` | `101` | `0` | `238 ms` |
| `vitattn_dp4a.comp` | `vitattn`, `vitattnnobda` (C=1024 32-head global cosine attention) | `12.3 KB` | `101` | `0` | `87 ms` |
| `fswin_wide_dp4a.comp` | All 12 C=64/128/256 Swin / DS / Fused-Upsample kernels | 17–43 KB | 112–120 | `0` | `323–388 ms` |
| `fswin32_dp4a.comp` | All 14 C=32 Swin / Pre / Post / Style Grade 1 & 2 + 8 Temporal variants | `16.4 KB` | 107–123 | `0` | `467–685 ms` |

---

## 3. Key Low-Level RDNA 2 / LLPC Discoveries

### 3.1 Defeating LLPC Blind Unrolling (36× Faster Compile, 1.6× Faster Runtime)
In `fswin_wide_dp4a.comp`, GLSL `[[dont_unroll]]` alone did **not** stop LLPC from unrolling outer head/group loops into 20,000+ instructions (`14,468 ms` compile, `237 VGPR`, I-cache thrashing). Making loop upper bounds runtime-uniform SGPRs via `subgroupBroadcastFirst((pc.tiles_x != 0u) ? uint(NR_HEADS) : 0u)` immediately:
- Cut `fswindsp256` compile time **`14,468 ms -> 384 ms` (37× faster)**
- Dropped VGPRs **`237 -> 120`** (zero scratch spills, higher occupancy)
- Accelerated wide Swin layers by **1.45×–1.65×**.

### 3.2 Clamp-Free `pack4_i8` Beats Hardware `packSnorm4x8` by 8–10% on LLPC
Because each quantization tile already computes its exact `max_abs`, folding `126.999 / max_abs` once per 32–64 elements guarantees values stay inside `[-127, +127]`. Replacing `packSnorm4x8` (which emits redundant per-element clamps + `* 127.0` scaling in LLPC) with clamp-free `ivec4(roundEven(v))` bit-packing gained **8–10%** across DP4A kernels while preserving full **`46.53 dB`** PSNR.

### 3.3 Aliased Ping-Pong Double-Buffering Inside Existing LDS Budgets
- **`gemm1x1_dp4a.comp`:** Added 4× coalesced quarter-wave loaders (`c4=(tid>>3)&3`, `subgroupShuffleXor(..., 8u/16u)`), bank-conflict-free `+1` stride, and ping-pong `shA[2]`/`shB[2]` double-buffering (`NR_DBUF` for `NR_NSLICES <= 2`) -> `-27%` on `gemmvact` (`2.94 -> 2.31 ms`), `-11%` on `gemmvqkvnorms`.
- **`fswin_wide_dp4a.comp`:** Aliased ping-pong `shWdb[2][8][72]`, `shWq[2][8][96]`, and `shWmid[2][8][32]` inside the existing `8,448 B` `shWork` union via `GL_EXT_shared_memory_block` -> eliminated ~350 barriers/window with **0 extra LDS bytes**.
- **`fswin32_dp4a.comp`:** Kept **exact FP16 `shRes[32][64]` & `shV16[16][64]`** + **exact FP32 `shSH[8][64]` & `shSWc[2][32]`** + ping-pong `shWc[2][4][32]` inside `16,128 B` (≤16 KB -> 8 waves/SIMD!). An A/B test attempting INT8 `shRes`/`shV` inflated VGPRs (`104 -> 141`, dropping occupancy 8→6 waves/SIMD and PSNR `46.53 -> 44.29 dB`) and was reverted.

### 3.4 Two Critical Windows Host ABI Bugs Caught by Live Shipping-Runtime Testing
Before shipping, we compiled a standalone harness (`scripts/test_windows_runtime.cpp`) linked directly against the exact `nr_runtime.o` / `nr_native_plan.o` inside `dlssnr-amd.asi`, which caught two silent Linux-vs-Windows divergences:
1. **`PushGemm` / `PushVAttn` BDA Offset Shift:** Windows `PushGemm` places 8 bytes of `uint act_lo, act_hi` immediately before `uint remap`. Without `-DNR_PUSH_BDA=1`, `gemm1x1_dp4a.comp` read the GPU arena address as the workgroup remap factor.
2. **`fswinimagepreds32*` Binding 5 Conflict:** Windows `nr_graph.cpp` binds `noise_buf` (16-byte dummy when `noise_buffer=0`) to binding 5 on `fswinimagepreds32*`, whereas our early pool write used binding 5. Routing `NR_POOL_F16` writes through binding 0 (`act_e4m3x4`) immediately restored PSNR from `30.18 dB` to **`46.53 dB`**.

---

## 4. Per-Kernel 1080p Profile (RX 6700 XT · 77 Dispatches · `47.150 ms` Total)

| Kernel Family | Count | GPU Time | Share |
|---|---:|---:|---:|
| `fswinimagepreds32nh` (Image Input + C=32 Swin + Pool) | 1 | `5.814 ms` | `12.3%` |
| `fswinimagepost32` (Post Blend + C=32 Swin + RGB Out) | 1 | `5.273 ms` | `11.2%` |
| `gemmproj` (ViT projections) | 15 | `3.577 ms` | `7.6%` |
| `fswin256` | 2 | `3.136 ms` | `6.7%` |
| `gemmvqkvnorms` (ViT fused QKV + Norm) | 8 | `2.703 ms` | `5.7%` |
| `fswin64` | 2 | `2.671 ms` | `5.7%` |
| `fswin32nh` | 2 | `2.635 ms` | `5.6%` |
| `gemmvact` (ViT FFN expand + SiLU) | 8 | `2.317 ms` | `4.9%` |
| `fswin128` | 2 | `2.193 ms` | `4.7%` |
| `fswindsp256` / `fswinfusedup256` | 2 | `3.585 ms` | `7.6%` |
| `fswindsp32nh` / `fswinfusedup32` | 2 | `3.091 ms` | `6.5%` |
| `fswindsp64` / `fswinfusedup64` | 2 | `2.972 ms` | `6.3%` |
| `fswindsp128` / `fswinfusedup128` | 2 | `2.431 ms` | `5.2%` |
| `vitattn` (32-head global cosine attention) | 8 | `1.289 ms` | `2.7%` |
| `gemmprojc` (C=512 projections) | 7 | `1.184 ms` | `2.5%` |
| `attn` (C=512 16-head Split-Swin attention) | 4 | `0.983 ms` | `2.1%` |
| `ffwd3` (C=512 3-stage grouped FFN) | 4 | `0.950 ms` | `2.0%` |
| Small GEMMs + `decups` | 5 | `0.346 ms` | `0.7%` |
| **TOTAL (All 77 Dispatches)** | **77** | **`47.150 ms`** | **`100.0%`** |

---

## 5. Live In-Game Telemetry (RX 6700 XT · DirectX 12)

### 5.1 Bodycam (Unreal Engine 5 / DX12)
Captured live from `dlssnr-amd.log` on RX 6700 XT during gameplay (19,487 presented frames, 0 crashes):
- **Native 1080p (`NRResolutionScale = 1.00`):** `47.36 ms` total (`network 47.07 ms`, D3D12→Vulkan bridge `route 0.29 ms`).
- **Tuned 1080p (`NRResolutionScale = 0.75`, `Natural` Style Grade Accel + `Extrapolation`):** **`29.7–30.4 ms`** (`network 29.67 ms`, `route 0.63 ms`), dipping to `~25 ms` on lighter views — smoothly playable with in-game FSR Frame Generation / Adrenalin AFMF 2.
- **Activation VRAM:** `271.5 MB` (1080p) / `159.3 MB` (810p) / `146.3 MB` (720p) + 16-bit half-VRAM temporal history (`temporal_post_fp32h16*`).

### 5.2 The Witcher 3: Wild Hunt Remastered v5.02 (DX12 + Native FSR Frame Generation)
Captured live from `dlssnr-amd.log` on RX 6700 XT (`5,206` game presents → **`8,774` displayed frames** including in-game FSR FG, `0` crashes):
- **Configuration:** `1920×1080` output, `NRResolutionScale = 0.75` (`1440×810` internal), `NRStyle = 1` (`Natural` w/ closed-form Style Grade Acceleration), `NRIntensity = 2.00`, `NRFastMethod = 1` (`Extrapolation`), **`NRFrameReuse = 1`**, **`NRAutoMask = 1`**.
- **Frame Times:** Full DP4A inference passes run in `29.69–31.08 ms` (`route 0.60–0.95 ms`); with `NRFrameReuse = 1` executing full inference on every 2nd game frame (`138` network evaluations per `276` hand-overs in 10 s), amortized NR cost drops to **`~15–19 ms`** (`19.64 ms` logged on-frame: `network 19.04 ms`, `route 0.60 ms`).
- **Native In-Game FSR Frame Generation Interop:** `amd_fidelityfx_framegeneration_dx12.dll` cleanly adopted the hook (`Present layers: FSR frame generation's HUD-less frame gets NR's change`), interpolating frames directly from the HUD-less DLSS 5 output while `HUD FIX` + `NRAutoMask = 1` kept minimap, health bar, and subtitles artifact-free.
- **Memory & Cold Build:** `159.3 MB` FP16 activation arena (`79.7 MB` packed), `251.1 MB` FP16 weight twins (`125.5 MB` packed), `17.2 s` total background graph + adapter build on first run (`1.5 MB` `pipeline.cache`).

---

## 6. Future Optimization Headroom (Without Custom ISA)

1. **Host-side pre-quantized INT8 weights (`nr_graph.cpp` + DP4A loaders):** Moves per-frame weight `FP16 -> INT8` quantization to one-time load, halving weight VRAM (`267 MB -> ~145 MB`) for higher Infinity Cache hit rate — estimated **-5 to -7 ms** at native 1080p (~37–40 ms) with zero visual loss.
2. **ViT KV-pooling / INT4 (`CC_SMALL_FP8_OPTIMIZED` for RDNA 2):** Estimated **-3 to -4 ms** additional gain on ViT blocks (~44 dB band).
