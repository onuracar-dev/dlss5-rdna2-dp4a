# DLSS 5 Neural Rendering — Native AMD RDNA 2 (100% INT8 DP4A) Port

> **No Tensor Cores. No WMMA. Just a 2021 AMD Radeon RX 6700 XT (RDNA 2 / `gfx1031`).**
>
> A from-scratch **100% native INT8 DP4A (`v_dot4_i32_i8`)** compute-shader backend and Windows PE host integration for [TheAutomatic/DLSSNR-AMD](https://github.com/TheAutomatic/DLSSNR-AMD) (upstream [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)), enabling NVIDIA's **DLSS 5 Neural Rendering (`CC_SMALL_FP8`, 31-block Swin + ViT network)** on **AMD RDNA 2 GPUs** (RX 6600 / 6650 XT / 6700 XT / 6750 XT / 6800 / 6800 XT / 6900 XT / 6950 XT & RDNA 2 APUs / Steam Deck) with **zero `GL_KHR_cooperative_matrix`**, **zero scratch spills**, and **46.45–46.53 dB PSNR vs NVIDIA RTX 5090**.

---

## v2 Breakthrough: Pre-Quantized INT8 Engine (`39.60 ms` @ 1080p, `-258.5 MB` VRAM) & Native `gfx1031` ISA Bypass

Building on v1 (`47.15–48.76 ms`), **v2 (`v2-prequant/`)** resolves **[Issue #2](https://github.com/onuracar-dev/dlss5-rdna2-dp4a/issues/2)** by hoisting all **150 E4M3 weight matrices (`112.80 MB`)** from per-frame shader FP16→INT8 conversion to a **one-time load-time INT8 pack (`~0.17 s` on CPU)**, eliminating the `266.9 MB` FP16 weight twin buffer completely, pairing it with a 5-op bit-level `u16vec2` E4M3 rounder (`0/63,490` normal mismatches) and 128-bit `ds_read_b128` aliased LDS schedules:

- **Native 1080p GPU Time:** **`39.60 ms` median** (`39.56 ms` min, `39.61 ms` profiled across all 77 dispatches) — **`-9.16 ms` (`-18.8%`)** vs v1 `48.76 ms` (**`189.2×`** faster than the `7,494.2 ms` CoopMat baseline!)
- **Weight VRAM Footprint:** **`141.8 MB`** (`133.4 MB` packed INT8 + `8.34 MB` FP16 scales) vs v1 `400.3 MB` — **SAVED `258.5 MB` (`-64.6%`)** for massive 96 MB Infinity Cache wins!
- **Visual Fidelity vs RTX 5090 (1080p):** **`46.45 dB` PSNR**, **`0.99979` SSIM**, **`0.848 / 255` MAE**, **`0.9915` Delta Correlation** (`std 9.08` vs NV `9.11`; vs RX 7900 XTX `46.16 dB`).
- **Pipeline Audit:** **59 / 59** inspected main + temporal SPIR-V pipelines (62 compiled total) pass with **`0` `GL_KHR_cooperative_matrix`** and **`0` scratch spills** (`VK_KHR_pipeline_executable_properties` + `VK_AMD_shader_info`).

| Resolution (v2 Pre-Quantized INT8 · RX 6700 XT) | GPU_TS Median | GPU_TS Min | Native FPS | Weight VRAM | Saved vs v1 |
|---|---:|---:|---:|---:|---:|
| **1080p** (`1920×1080`, `CC_SMALL_FP8`) | **`39.603 ms`** | `39.557 ms` | **25.3 FPS** | `141.8 MB` | **`-258.5 MB`** |
| **Witcher 3 1080p** (`1920×1080` real-game frame) | **`39.603 ms`** | `39.565 ms` | **25.3 FPS** | `141.8 MB` | **`-258.5 MB`** |
| **900p** (`1600×900`) | **`30.096 ms`** | `30.089 ms` | **33.2 FPS** | `136.9 MB` | **`-249.6 MB`** |
| **720p** (`1280×720`) | **`20.963 ms`** | `20.917 ms` | **47.7 FPS** | `131.7 MB` | **`-240.2 MB`** |

![v2 Pre-Quantized INT8 Split: Left NVIDIA RTX 5090 vs Right RX 6700 XT (39.60 ms, 46.45 dB)](docs/images/06_v2_int8_vs_rtx5090_split.png)
![The Witcher 3 1080p Real-Game Output — RX 6700 XT v2 Pre-Quantized INT8 (39.60 ms)](docs/images/07_v2_witcher3_1080p.png)

> **Issue #1 Breakthrough — Standalone Windows RDNA 2 (`gfx1031`) Native ISA & Live `VK_KHR_pipeline_binary` Bypass:**
> We also proved live on Adrenalin 26.11.2 that hand-written `amd_comgr`-assembled `gfx1031` machine code (`429` instructions, `2,060 B`, `v_dot4c_i32_i8`, **`64 VGPR`** vs LLPC `112–128`, **`4.67×`** higher DP4A/`s_waitcnt` ratio) can be spliced directly into a PAL AMDGPU ELF and loaded via `vkCreatePipelineBinariesKHR` (`0xDEADBEEF` sentinel proof, `0` mismatches), hitting **`25.16 TOPS` (`0.2134 ms`)** in CU mode (`wgp_mode=0`) — beating both Vulkan LLPC (`24.77 TOPS`) and ROCm 7.13 HIP (`17.12 TOPS`, **`1.47×` faster**).
>
> - Standalone repo + pre-built Windows x64 benchmark release: **[onuracar-dev/rdna2-pal-isa-bypass](https://github.com/onuracar-dev/rdna2-pal-isa-bypass)**
> - Full v2 + ISA engineering report: **[docs/V2_OPTIMIZATION_AND_ISA_REPORT.md](docs/V2_OPTIMIZATION_AND_ISA_REPORT.md)** · v2 shader & host patch sources: **[v2-prequant/](v2-prequant/)**

---

## Visual Verification (Live on RX 6700 XT)

### 1. Live In-Game — The Witcher 3: Wild Hunt Remastered v5.02 (DX12 · 1080p · ~19 ms avg w/ FrameReuse + Native FSR FG)
![The Witcher 3 White Orchard River Split: DLSS 5 OFF vs RX 6700 XT RDNA 2 DP4A](docs/images/04_witcher3_river_split.png)
![The Witcher 3 Geralt & Roach Split: DLSS 5 OFF vs RX 6700 XT RDNA 2 DP4A](docs/images/05_witcher3_roach_split.png)

<details>
<summary><b>Full-Frame Uncropped Comparisons — Scene #6 (River) & Scene #9 (Geralt & Roach): DLSS 5 OFF vs ON</b></summary>

| DLSS 5 OFF (Native DX12) | RX 6700 XT · DLSS 5 ON (RDNA 2 INT8 DP4A) |
|---|---|
| ![Witcher 3 River OFF](docs/images/witcher3/06_river_nr_off.png) | ![Witcher 3 River ON](docs/images/witcher3/06_river_nr_on.png) |
| ![Witcher 3 Roach OFF](docs/images/witcher3/09_roach_nr_off.png) | ![Witcher 3 Roach ON](docs/images/witcher3/09_roach_nr_on.png) |

</details>

> **Live Telemetry (`dlssnr-amd.log`, 5,206 game presents -> 8,774 displayed frames, 0 crashes):** At `NRResolutionScale = 0.75` (`1440×810` internal, `159.3 MB` FP16 activation arena), full DP4A passes run in `29.7–31.0 ms`, **`NRFrameReuse = 1`** amortizes inference across `2×` frames down to **`~15–19 ms`** (`19.64 ms` logged on-frame), and **in-game FSR Frame Generation** seamlessly adopts the HUD-less NR output (`HUD FIX` + `NRAutoMask = 1` keeps minimap, health bar & quest text untouched!).

### 2. Live In-Game — Bodycam (Unreal Engine 5 / DirectX 12 · 1080p · 25–30 ms)
![Bodycam Courtyard Split: DLSS 5 OFF vs RX 6700 XT RDNA 2 DP4A](docs/images/02_bodycam_courtyard_split.png)
![Bodycam Stairs Split: DLSS 5 OFF vs RX 6700 XT RDNA 2 DP4A](docs/images/01_bodycam_stairs_split.png)

### 3. Quality Reference — AMD RX 6700 XT (2021) vs NVIDIA RTX 5090 (1080p `CC_SMALL_FP8`)
![RX 6700 XT RDNA 2 DP4A vs NVIDIA RTX 5090 Reference](docs/images/03_rx6700xt_vs_rtx5090_1080p.png)

| Metric (1920×1080 `CC_SMALL_FP8`) | RX 6700 XT (RDNA 2 DP4A) vs RTX 5090 |
|---|---:|
| **PSNR vs NVIDIA RTX 5090** | **`46.53 dB`** |
| **PSNR vs AMD RX 7900 XTX (RDNA 3)** | **`46.20 dB`** |
| **Delta Correlation (NR Edit Signal)** | **`0.9917`** (`Delta std = 8.97` vs NV `9.11`) |
| **Mean Absolute Pixel Difference (`0..255`)** | **`0.85 / 255`** *(raw input vs 5090 is `7.33 / 255`)* |
| **Pixels within `±1` / `±2` / `±4` levels** | **`83.3%`** / **`96.0%`** / **`99.7%`** |

---

## Engineering Progression (189× Speedup on RX 6700 XT @ Native 1080p)

| Stage | Architecture | 1080p GPU Time | Speedup | RTX 5090 PSNR | Notes |
|---|---|---:|---:|---:|---|
| **Baseline** | LLPC `GL_KHR_cooperative_matrix` | `7,494.2 ms` | `1.0×` | `28.76 dB` (broken) | 5–7 min compile, heavy scratch spills |
| **Stage 2B** | Pure Wave32 Virtual WMMA (`v_pk_fma_f16`) | `349.6 ms` | `21.4×` | `49.41 dB` | CoopMat fully removed |
| **Stage 2C** | Hybrid DP4A (GEMM + FFWD3 + 18 Swin, FP16 Attn) | `69.5 ms` | `107.8×` | `46.59 dB` | `attn` / `vitattn` still FP16 |
| **v1 (Stage 2G)** | 100% Native RDNA 2 INT8 DP4A (FP16 weight twins) | `47.15–48.76 ms` | `158.9×` | `46.53 dB` | 0 CoopMat, 0 scratch, `400.3 MB` weight VRAM |
| **v2 (Pre-Quant INT8)** | **Load-time Pre-Quantized INT8 + 5-Op E4M3 + 128-bit LDS (`v2-prequant/`)** | **`39.60 ms` GPU** | **`189.2×`** | **`46.45 dB`** | **0 CoopMat, 0 scratch, `141.8 MB` weight VRAM (`-258.5 MB` / `-64.6%`)** |

---

## Live Multi-Resolution Benchmarks (RX 6700 XT · Adrenalin 26.11.2 · Shipping Windows Runtime)

| Internal NR Resolution | Windows `nr::Runtime` Frame Time | Raw NR FPS | With In-Game FSR FG / **AFMF 2** | Activation VRAM (FP16 twin) |
|---|---:|---:|---:|---:|
| **1080p** (`1920×1080`, `1.00`) | **`47.15 ms` GPU** (`49–51 ms` wall) | **~20–21 FPS** | **~40–80 FPS** *(+ FrameReuse / FG)* | `271.5 MB` |
| **900p** (`1600×900`, `0.83`) | **`40.40 ms`** | **24.8 FPS** | **~50–95 FPS** | `212.3 MB` |
| **810p** (`0.75` scale, live Bodycam DX12) | **`29.70 ms`** *(route `0.29–0.65 ms`)* | **33.7 FPS** | **~65–110 FPS** | `159.3 MB` |
| **810p + FrameReuse** (live Witcher 3 v5.02 DX12) | **`~15–19 ms` avg** *(`29.7 ms` full / `2×` reuse; `19.64 ms` logged)* | **~52+ FPS** *(eff.)* | **~55–90+ FPS** *(native in-game FSR FG!)* | `159.3 MB` |
| **720p** (`1280×720`, `0.67`) | **`26.34 ms`** | **38.0 FPS** | **~75–145 FPS** | `146.3 MB` |
| **540p** (`960×540`, `0.50`) | **`17.23 ms`** | **58.0 FPS** | **~115–220 FPS** | `78.9 MB` |

> **Estimated scaling on wider RDNA 2 cards (same 100% DP4A shaders):**
> - **RX 6800 (60 CU):** ~31–34 ms native 1080p
> - **RX 6800 XT (72 CU):** ~26–28 ms native 1080p (~36–39 FPS raw!)
> - **RX 6900 XT / 6950 XT (80 CU):** ~23–25 ms native 1080p (~40–43 FPS raw!)

See the full technical deep-dives in [docs/RDNA2_ENGINEERING_REPORT.md](docs/RDNA2_ENGINEERING_REPORT.md) (v1) and [docs/V2_OPTIMIZATION_AND_ISA_REPORT.md](docs/V2_OPTIMIZATION_AND_ISA_REPORT.md) (v2 Pre-Quantized INT8 + `gfx1031` PAL ISA bypass).

---

## Quick Install (Windows 64-bit Games)

> **Important (Proprietary Exclusions):** This repository and its GitHub Releases do **not** contain NVIDIA's `nvngx_dlssnr.dll` or extracted neural rendering weights (`CC_SMALL_FP8.bin` / `CC_SILVER_AARDWOLD.bin`). You must extract `CC_SMALL_FP8.bin` from your own legitimate copy of `nvngx_dlssnr.dll` (`310.9.16.0`) using upstream [DLSSNR-AMD](https://github.com/TheAutomatic/DLSSNR-AMD)'s `dlssnr_extract_model.exe`.

1. Download the latest **model-free** release archive from **GitHub Releases** (`dlss5-rdna2-dp4a-win64-*.zip`).
2. Extract these 4 items next to the game's real 64-bit `.exe`:
   - `dxgi.dll`
   - `dlssnr-amd.asi`
   - `dlssnr-amd.ini`
   - `dlssnr-amd\`
   *(For Unreal Engine 4/5 games, place them inside `<Game>\<GameName>\Binaries\Win64\` beside `*-Win64-Shipping.exe`, not next to the root launcher `.exe`!)*
3. Place your extracted `CC_SMALL_FP8.bin` inside `<game_exe_dir>\dlssnr-amd\CC_SMALL_FP8.bin`.
4. Launch the game (**offline / single-player only — never drop `dxgi.dll` into anti-cheat protected multiplayer games!**):
   - **`End`** — Open **NR Control** overlay (`Natural` / `Cinematic` style, `Resolution scale`, `Intensity`, `Passes (fast) -> Extrapolation`, `HUD FIX`, live GPU ms).
   - **`F6`** — Toggle DLSS 5 Neural Rendering on/off live.
   - **`F5`** — Capture synchronized `NR_OFF` + `NR_ON` PNG screenshot pair into `NR Screenshots/`.
5. For the smoothest frame rate on RX 6600 / 6700 XT: enable in-game **FSR Frame Generation** or **AMD Adrenalin AFMF 2**, and try `Resolution scale = 0.75` (1080p screen stays sharp!).

---

## Building from Source

Requirements: Windows 11, WinLibs MinGW-w64 GCC (`x86_64-w64-mingw32-g++`), Python 3.11+, `glslang` (`vulkan1.3`), `slangc` (for RenoDX HLSL->SPIR-V), and a checkout of `TheAutomatic/DLSSNR-AMD` (branch `010-dev`).

```powershell
# 1. Clone upstream DLSSNR-AMD and apply the RDNA 2 host patch
git clone -b 010-dev https://github.com/TheAutomatic/DLSSNR-AMD.git
git -C DLSSNR-AMD apply ..\patches\dlssnr-amd-rdna2-windows.patch

# 2. Build all Windows PE binaries + 150 RDNA 2 DP4A/outer SPIR-V shaders
python scripts\build_windows_pe.py
```

---

## Credits & License

- **License:** [PolyForm Noncommercial License 1.0.0](LICENSE) — strictly **noncommercial** and **free**. Commercial resale, paid bundles, or paid tuning/install services are strictly prohibited (see [NOTICE](NOTICE)).
- **Upstream Projects:** Built upon [TheAutomatic/DLSSNR-AMD](https://github.com/TheAutomatic/DLSSNR-AMD) and upstream [mochizuki0323/DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD) (MIT). All original copyright notices and `Required Notice:` lines are preserved verbatim in [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).
- **Third-Party Components:** RenoDX, Dear ImGui, MinHook, Inter font, AMD FidelityFX FSR 1 (see [THIRD_PARTY.md](THIRD_PARTY.md)).
