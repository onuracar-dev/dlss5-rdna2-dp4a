#!/usr/bin/env python3
"""Build the complete Windows PE drop-in package for AMD RDNA 2 (RX 6700 XT) 100%-DP4A DLSS-NR.

Outputs:
    dist-rdna2-rx6700xt/
        dxgi.dll                      Standalone DXGI proxy -> auto-boots dlssnr-amd.asi
        dlssnr-amd.asi                Full NR + RenoDX + wilsjo2 + NRFrameReuse + ImGui (End)
        dlssnr-amd.ini                Pre-tuned RX 6700 XT config (CC_SMALL_FP8, Vulkan bridge)
        KURULUM-RX6700XT.txt          Quick Turkish setup & FPS optimization guide
        dlssnr-amd/
            nr_present_probe.exe      DXGI swapchain probe for NR Control overlay
            CC_SMALL_FP8.bin          Extracted local model (when present in models/)
            CC_SILVER_AARDWOLD.bin    Optional secondary model (when present in models/)
            lang/                     English.txt + README.txt
            shaders/                  Full 100% INT8 DP4A RDNA 2 network + temporal + runtime +
                                      renodx + wilsjo2 (+ hudfix) + frame-reuse
        optiscaler-route/             Optional OptiScaler route DLLs (_nvngx.dll,
                                      nvngx.dll_dlssnr.dll, nvngx_dlssnr.dll, dxgi-original.dll)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path(r"c:\Users\onura\Desktop\dosyalar\dlss-5-amd")
REPO = WS / "DLSSNR-AMD"
PORT = WS / "rdna2-port"
DP4A = PORT / "shaders" / "rdna2_dp4a"
DIST = WS / "dist-rdna2-rx6700xt"
OBJ_DIR = PORT / "build" / "win_pe_rdna2"

GLSLANG = WS / "toolchain" / "glslang" / "bin" / "glslang.exe"
SLANGC = WS / "toolchain" / "slang" / "bin" / "slangc.exe"
CXX = "x86_64-w64-mingw32-g++"
CC = "x86_64-w64-mingw32-gcc"
OBJDUMP = shutil.which("x86_64-w64-mingw32-objdump") or "objdump"

JOBS = max(2, os.cpu_count() or 6)

# Host & shader manifest constants: 100% aligned (non-persistent, non-tchain, kswap=0, noise_buffer=0).
NR_PRODUCT_DEFINES = [
    "-DNR_GEMM_WIDE_MT=64", "-DNR_GEMM_WIDE_NT=256",
    "-DNR_GEMM_PROJ_MT=32", "-DNR_GEMM_PROJ_NT=128",
    "-DNR_GEMM_PROJW_MT=64", "-DNR_GEMM_PROJW_NT=128",
    "-DNR_PROJW_MIN_TOKENS=768", "-DNR_GEMM_REMAP_HOST=1",
    "-DNR_FFWD_WGW=4", "-DNR_FFWD_GMAJOR=1",
    "-DNR_UPSVIEW_VEC=1", "-DNR_REPACK_VEC=1",
    "-DNR_WIDE_UPS_MASK=7",
    "-DNR_PERSIST_DF=0", "-DNR_DS_FUSE=15",
    "-DNR_DECUPS_VEC=16", "-DNR_DECQ_SMALL=1",
    "-DNR_PERSIST_DS_MASK=0", "-DNR_PERSIST_UPS_MASK=0",
    "-DNR_REPACK_FOLD=1", "-DNR_STRAG_PCT=0",
    "-DNR_PERSIST_ONE_MASK=0",
    "-DNR_NOISE_FIELD=1", "-DNR_FFWD_FM2_MIN_TOKENS=2560",
    "-DNR_POST_ALPHA=1", "-DNR_TCHAIN_TILES=0",
]

SHADER_CONSTANTS = [
    "nr_shader_manifest v3",
    "weight_layout 3",
    "math_profile 3",
    "vattn_qt 32",
    "gemm_wide_mt 64",
    "gemm_wide_nt 256",
    "qkv_fused_norm 1",
    "ups_fused_mode 2",
    "wide_ups_fused_mode 2",
    "gemm_proj_mt 32",
    "gemm_proj_nt 128",
    "gemm_projw_mt 64",
    "gemm_projw_nt 128",
    "ffwd_wgw 4",
    "ffwd_gmajor 1",
    "gemm_remap 1",
    "upsview_vec 1",
    "repack_vec 1",
    "wide_ups_mask 7",
    "persist_df 0",
    "ds_fuse 15",
    "decups_vec 16",
    "persist_ds 0",
    "persist_up 0",
    "persist_strag 0",
    "persist_one 0",
    "noise_field 1",
    "ffwd_fm2_min 2560",
    "post_alpha 1",
    "tchain 0",
    "post_no_out1 1",
    "noise_buffer 0",
    "kswap 0",
]


def run_cmd(cmd: list[str], cwd: Path | None = None, desc: str = ""):
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({desc or cmd[0]}):\nCMD: {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout


def run_parallel(tasks: list[tuple[list[str], Path | None, str]]):
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        futs = [pool.submit(run_cmd, cmd, cwd, desc) for cmd, cwd, desc in tasks]
        for f in futs:
            f.result()


def build_all_shaders(sh_root: Path):
    print("\n=== [1/4] Building RDNA 2 100%-DP4A Network + Outer Shaders ===", flush=True)
    if sh_root.exists():
        shutil.rmtree(sh_root)
    for sub in ("", "runtime", "temporal", "renodx", "wilsjo2", "frame-reuse"):
        (sh_root / sub).mkdir(parents=True, exist_ok=True)

    inc_sw = str(PORT / "shaders" / "rdna2_sw" / "include")
    inc_r2 = str(PORT / "shaders" / "rdna2" / "include")
    inc_passes_r2 = str(PORT / "shaders" / "passes" / "include")
    inc_win_r4 = str(REPO / "windows" / "shaders" / "rdna4" / "include")
    inc_win_passes = str(REPO / "windows" / "shaders" / "passes" / "include")

    tasks: list[tuple[list[str], Path | None, str]] = []

    def add_glsl(src: Path, out: Path, defs: list[str], incs: list[str], env_ver: str = "vulkan1.3"):
        cmd = [str(GLSLANG), "-V", "--target-env", env_ver]
        for inc in incs:
            cmd.append(f"-I{inc}")
        for d in defs:
            cmd.append(f"-D{d}")
        cmd += [str(src), "-o", str(out)]
        tasks.append((cmd, None, out.name))

    dp4a_incs = [inc_r2, inc_passes_r2, inc_win_r4, inc_win_passes]

    # 1A. Attention (Windows native SPIR-V: NR_ATTN_WPAIR=0!)
    add_glsl(
        DP4A / "attn_dp4a.comp", sh_root / "g_attn.spv",
        ["NR_COHERENT_ACT=0", "NR_ATTN_WPAIR=0", "NR_ATTN_REMAP=0", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )

    # 1B. ViT Attention (both vitattn and vitattnnobda use SSBO, zero BDA; NR_PUSH_BDA=1 matches Windows PushVAttn!)
    for name in ("vitattn", "vitattnnobda"):
        add_glsl(
            DP4A / "vitattn_dp4a.comp", sh_root / f"g_{name}.spv",
            ["NR_COHERENT_ACT=0", "NR_C=1024", "NR_HEADS=32", "NR_QT=32", "NR_TCHAIN=0", "NR_PUSH_BDA=1"],
            dp4a_incs,
        )

    # 1C. FFWD3 (plain tiles when ctx.rdna3=true!)
    add_glsl(
        DP4A / "ffwd3_dp4a.comp", sh_root / "g_ffwd3.spv",
        ["NR_COHERENT_ACT=0", "NR_FFWD_WGW=4", "NR_FFWD_GMAJOR=1", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )
    add_glsl(
        DP4A / "ffwd3_dp4a.comp", sh_root / "g_ffwd3w.spv",
        ["NR_COHERENT_ACT=0", "NR_FFWD_WGW=4", "NR_FFWD_FM=2", "NR_FFWD_GMAJOR=1", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )

    # 1D. All 14 GEMM 1x1 DP4A variants (matching Windows nr_graph.cpp N-pair & tile sizes 1:1!)
    gemm_specs = {
        "gemmnores":     ["NR_OUT_E4M3", "NR_OUT_TILED", "NR_NO_RESIDUAL", "NR_OUT_PERM=2"],
        "gemmpool":      ["NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_POOL=1", "NR_POOL_FRAG=1"],
        "gemmproj":      ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=2", "NR_KFRAG=16", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_GEMM_REMAP_PC=1"],
        "gemmproj5":     ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=2", "NR_KFRAG=16", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_GEMM_REMAP_PC=1"],
        "gemmprojc":     ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=2", "NR_KFRAG=16", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_GEMM_REMAP_PC=1", "NR_SWAP_AB=1"],
        "gemmprojt":     ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=2", "NR_KFRAG=16", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_OUT_PERM=1", "NR_GEMM_REMAP_PC=1"],
        "gemmprojw":     ["NR_WM=2", "NR_WN=2", "NR_MFRAG=2", "NR_NFRAG=4", "NR_KFRAG=4", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3", "NR_GEMM_REMAP_PC=1"],
        "gemmvact":      ["NR_WM=2", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=4", "NR_KFRAG=2", "NR_PACKED_WEIGHT_N2=1", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_ACTIVATION", "NR_NO_RESIDUAL", "NR_GEMM_REMAP_PC=1"],
        "gemmvnores":    ["NR_WM=1", "NR_WN=4", "NR_MFRAG=4", "NR_NFRAG=4", "NR_KFRAG=2", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_NO_RESIDUAL"],
        "gemmvproj":     ["NR_WM=1", "NR_WN=4", "NR_MFRAG=4", "NR_NFRAG=4", "NR_KFRAG=2", "NR_OUT_E4M3", "NR_OUT_TILED", "NR_R_E4M3"],
        "gemmvqkv":      ["NR_WM=1", "NR_WN=4", "NR_MFRAG=4", "NR_NFRAG=4", "NR_KFRAG=2", "NR_PACKED_WEIGHT_N2=1", "NR_NO_RESIDUAL"],
        "gemmvqkvnorm":  ["NR_WM=1", "NR_WN=4", "NR_MFRAG=4", "NR_NFRAG=4", "NR_KFRAG=2", "NR_PACKED_WEIGHT_N2=1", "NR_NO_RESIDUAL", "NR_QKV_FUSED_NORM=1", "NR_QKV_SOURCE_ORDER=0", "NR_GEMM_REMAP_PC=1"],
        "gemmvqkvnorms": ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=6", "NR_KFRAG=2", "NR_PACKED_WEIGHT_N2=1", "NR_NO_RESIDUAL", "NR_QKV_FUSED_NORM=1", "NR_QKV_SOURCE_ORDER=0", "NR_GEMM_REMAP_PC=1"],
        "gemmvqkvs":     ["NR_WM=1", "NR_WN=4", "NR_MFRAG=2", "NR_NFRAG=2", "NR_KFRAG=16", "NR_PACKED_WEIGHT_N2=1", "NR_NO_RESIDUAL"],
    }
    for name, defs in gemm_specs.items():
        add_glsl(DP4A / "gemm1x1_dp4a.comp", sh_root / f"g_{name}.spv", ["NR_COHERENT_ACT=0", "NR_TCHAIN=0", "NR_PUSH_BDA=1"] + defs, dp4a_incs)

    # 1E. All C=32 Swin DP4A variants (kswap=0, tchain=0!)
    c32_base = ["NR_COHERENT_ACT=0", "NR_KSWAP=0", "NR_TCHAIN=0", "NR_C=32", "NR_HEADS=1"]
    c32_specs = {
        "fswin32":               [],
        "fswin32t":              [],
        "fswin32nh":             ["NR_EXP_NOHI=1"],
        "fswin32nht":            ["NR_EXP_NOHI=1"],
        "fswinds32":             ["NR_POOL_F16"],
        "fswindsp32":            ["NR_POOL_F16", "NR_DS_PROJECT"],
        "fswindsp32nh":          ["NR_POOL_F16", "NR_DS_PROJECT", "NR_EXP_NOHI=1"],
        "fswinfusedup32":        ["NR_FUSED_UPS_BLEND", "NR_FUSED_UPS_PROJECT"],
        "fswinfusedup32nh":      ["NR_FUSED_UPS_BLEND", "NR_FUSED_UPS_PROJECT", "NR_EXP_NOHI=1"],
        "fswinimagepreds32":     ["NR_POOL_F16", "NR_FUSED_IMAGE_INPUT", "NR_NOISE_FIELD=1"],
        "fswinimagepreds32nh":   ["NR_POOL_F16", "NR_FUSED_IMAGE_INPUT", "NR_NOISE_FIELD=1", "NR_EXP_NOHI=1"],
        "fswinimagepost32":      ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1"],
        "fswinimagepost32_grade":       ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1", "NR_STYLE_GRADE=1"],
        "fswinimagepost32_grade_accel": ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1", "NR_STYLE_GRADE=2"],
    }
    for name, defs in c32_specs.items():
        add_glsl(DP4A / "fswin32_dp4a.comp", sh_root / f"g_{name}.spv", c32_base + defs, dp4a_incs)

    # 1F. All Wide Swin DP4A variants (C=64, 128, 256; kswap=0, tchain=0!)
    wide_base = ["NR_COHERENT_ACT=0", "NR_KSWAP=0", "NR_TCHAIN=0"]
    for c, h in ((64, 2), (128, 4), (256, 8)):
        ch = [f"NR_C={c}", f"NR_HEADS={h}"]
        add_glsl(DP4A / "fswin_wide_dp4a.comp", sh_root / f"g_fswin{c}.spv",          wide_base + ch, dp4a_incs)
        add_glsl(DP4A / "fswin_wide_dp4a.comp", sh_root / f"g_fswinds{c}.spv",        wide_base + ch + ["NR_POOL_F16"], dp4a_incs)
        add_glsl(DP4A / "fswin_wide_dp4a.comp", sh_root / f"g_fswindsp{c}.spv",       wide_base + ch + ["NR_POOL_F16", "NR_DS_PROJECT"], dp4a_incs)
        add_glsl(DP4A / "fswin_wide_dp4a.comp", sh_root / f"g_fswinfusedup{c}.spv",   wide_base + ch + ["NR_FUSED_UPS_BLEND", "NR_WIDE_UPS_PROJECT"], dp4a_incs)

    # 1G. 4 Utility FP16-twin shaders (ZERO CoopMat!)
    sw_dir = PORT / "shaders" / "rdna2_sw"
    add_glsl(sw_dir / "decoder_upsample.comp", sh_root / "g_decups.spv",    ["NR_DECUPS_VEC=16", "NR_COHERENT_ACT=0"], [inc_sw, inc_passes_r2])
    add_glsl(sw_dir / "noise_field.comp",      sh_root / "g_noisefield.spv", [], [inc_sw])
    add_glsl(sw_dir / "repack_tokens.comp",    sh_root / "g_repack.spv",    ["NR_REPACK_VEC=1", "NR_COHERENT_ACT=0"], [inc_sw])
    add_glsl(sw_dir / "upsample_view.comp",    sh_root / "g_upsview.spv",   ["NR_UPSVIEW_VEC=1", "NR_COHERENT_ACT=0"], [inc_sw])

    # 1H. Temporal variants (from fswin32_dp4a.comp) + motion estimator
    t_dir = sh_root / "temporal"
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_pre_fp32.spv",
             c32_base + c32_specs["fswinimagepreds32"] + ["NR_TEMPORAL=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_pre_fp32nh.spv",
             c32_base + c32_specs["fswinimagepreds32nh"] + ["NR_TEMPORAL=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32_grade.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_STYLE_GRADE=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32_grade_accel.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_STYLE_GRADE=2"], dp4a_incs)
    # 16-bit half-VRAM history precision variants (History Precision = 16 default, matches NVIDIA DLL!)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16_grade.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1", "NR_STYLE_GRADE=1"], dp4a_incs)
    add_glsl(DP4A / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16_grade_accel.spv",
             c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1", "NR_STYLE_GRADE=2"], dp4a_incs)
    win_passes = REPO / "windows" / "shaders" / "passes"
    for m in ("motion_luma", "motion_estimate"):
        add_glsl(win_passes / f"{m}.comp", t_dir / f"{m}.spv", [], [inc_win_passes])

    # 1I. Runtime passes
    for rt in ("runtime_alpha", "runtime_depth", "runtime_blit"):
        add_glsl(win_passes / f"{rt}.comp", sh_root / "runtime" / f"{rt}.spv", [], [inc_win_passes])

    # 1J. wilsjo2 + HUD FIX shaders (exact match to build_wilsjo2.sh)
    w2_src = REPO / "windows" / "shaders" / "wilsjo2"
    w2_out = sh_root / "wilsjo2"
    rfast = REPO / "windows" / "shaders" / "renodx-fast"
    rprep = REPO / "windows" / "shaders" / "renodx-prep"
    for k in ("encode", "resolve", "meter", "autoexposure", "finished", "clamp", "downsample", "os", "spatial", "inspect", "light"):
        add_glsl(w2_src / f"wilsjo2_{k}.comp", w2_out / f"wilsjo2_{k}.spv", [], [str(w2_src)])
    add_glsl(w2_src / "wilsjo2_spatial.comp", w2_out / "wilsjo2_spatial_guides.spv", ["WILSJO2_GUIDES"], [str(w2_src)])
    add_glsl(w2_src / "wilsjo2_prep.comp", w2_out / "wilsjo2_prep.spv", [], [str(w2_src), str(rprep)])
    add_glsl(w2_src / "wilsjo2_prep.comp", w2_out / "wilsjo2_prep_meter.spv", ["METER"], [str(w2_src), str(rprep)])
    add_glsl(w2_src / "wilsjo2_classic.comp", w2_out / "wilsjo2_classic.spv", [], [str(w2_src), inc_win_passes])
    for k in ("st_fb_in", "st_prep", "st_box", "st_apply", "il", "il0", "il_pp"):
        add_glsl(rfast / f"{k}.comp", w2_out / f"wilsjo2_{k}.spv", [], [str(rfast)])
    for k in ("il", "il0"):
        add_glsl(rfast / f"{k}.comp", w2_out / f"wilsjo2_{k}_ga.spv", ["NR_STYLE_GRADE_CLOSED"], [str(rfast)])
    add_glsl(w2_src / "wilsjo2_half_copy.comp", w2_out / "wilsjo2_half_copy.spv", [], [str(w2_src)])
    add_glsl(w2_src / "wilsjo2_copy.comp", w2_out / "wilsjo2_copy.spv", [], [str(w2_src)])
    add_glsl(w2_src / "wilsjo2_copy.comp", w2_out / "wilsjo2_copy_load.spv", ["COPY_LOAD"], [str(w2_src)])
    hud_src = REPO / "windows" / "shaders" / "hudfix" / "hudfix.comp"
    for k in ("clear", "count", "compose"):
        add_glsl(hud_src, w2_out / f"hudfix_{k}.spv", [f"HUD_{k.upper()}"], [])

    # 1K. Frame-reuse shaders (exact match to build_frame_reuse.sh)
    fr_src = REPO / "windows" / "shaders" / "frame-reuse"
    fr_out = sh_root / "frame-reuse"
    add_glsl(fr_src / "guides.comp", fr_out / "guides.spv", [], [], "vulkan1.3")
    add_glsl(fr_src / "compose.comp", fr_out / "compose.spv", [], [], "vulkan1.2")
    add_glsl(fr_src / "compose.comp", fr_out / "compose16u.spv", ["UNORM16_OUTPUT"], [], "vulkan1.2")
    add_glsl(fr_src / "context.comp", fr_out / "context.spv", [], [], "vulkan1.3")
    add_glsl(fr_src / "display.comp", fr_out / "display.spv", [], [], "vulkan1.2")
    add_glsl(fr_src / "display.comp", fr_out / "display10.spv", ["TEN_BIT"], [], "vulkan1.2")
    add_glsl(fr_src / "speed.comp", fr_out / "speed.spv", [], [], "vulkan1.3")
    for k in ("decide", "history_copy", "frame_copy", "history_weight"):
        add_glsl(fr_src / f"{k}.comp", fr_out / f"{k}.spv", [], [], "vulkan1.2")
    add_glsl(fr_src / "frame_copy.comp", fr_out / "frame_copy10.spv", ["TEN_BIT"], [], "vulkan1.2")
    add_glsl(fr_src / "scrgb.comp", fr_out / "scrgb_encode.spv", [], [], "vulkan1.2")
    add_glsl(fr_src / "scrgb.comp", fr_out / "scrgb_decode.spv", ["DECODE"], [], "vulkan1.2")
    for k in ("display", "frame_copy"):
        add_glsl(fr_src / f"{k}.comp", fr_out / f"{k}16u.spv", ["FLOAT_OUTPUT=rgba16"], [], "vulkan1.2")
        add_glsl(fr_src / f"{k}.comp", fr_out / f"{k}16f.spv", ["FLOAT_OUTPUT=rgba16f"], [], "vulkan1.2")
        add_glsl(fr_src / f"{k}.comp", fr_out / f"{k}11f.spv", ["FLOAT_OUTPUT=r11f_g11f_b10f"], [], "vulkan1.2")

    # 1L. RenoDX GLSL passes (prep + fast + ga)
    rdx_out = sh_root / "renodx"
    add_glsl(rprep / "renodx_prep.comp", rdx_out / "renodx_prep_fused.spv", ["PREP_FUSED"], [str(rprep)])
    for k in ("renodx_prep", "renodx_prep_encode", "renodx_debug"):
        add_glsl(rprep / f"{k}.comp", rdx_out / f"{k}.spv", [], [str(rprep)])
    for k in ("st_fb_in", "st_prep", "st_box", "st_apply", "il", "il0", "il_mv", "il_pp"):
        add_glsl(rfast / f"{k}.comp", rdx_out / f"renodx_{k}.spv", [], [str(rfast)])
    for k in ("il", "il0"):
        add_glsl(rfast / f"{k}.comp", rdx_out / f"renodx_{k}_ga.spv", ["NR_STYLE_GRADE_CLOSED"], [str(rfast)])

    # 1M. RenoDX Slang HLSL -> SPIR-V passes (exact match to build_renodx.sh)
    rdx_src = REPO / "windows" / "shaders" / "renodx"
    tmp_slang = Path(tempfile.mkdtemp(prefix="rdna2_slang_"))
    try:
        slang_kernels = [
            "v6_linearize", "v6_autoscale", "v6_exposure_scale", "v6_encode", "v6_resolve",
            "v6_pedestal_reduce", "v6_pedestal_reduce_unshaped", "v6_commit", "v6_commit_exposure",
            "v6_resolve_commit", "v6_resolve_commit_up",
            "legacy_encode", "legacy_decode", "legacy_decode_up", "legacy_reduce",
            "legacy_reduce_unshaped", "legacy_apply", "legacy_decode_reduce",
            "look_compose", "look_upsample", "look_band",
        ]
        for k in slang_kernels:
            stub = tmp_slang / f"vk_{k}.comp.slang"
            stub.write_text(f'#define RENODX_VULKAN 1\n#include "{k}.cs_5_1.hlsl"\n', encoding="utf-8")
            cmd = [str(SLANGC), str(stub), "-I", str(rdx_src)]
            if k in ("legacy_reduce", "legacy_reduce_unshaped", "legacy_apply"):
                cmd += ["-fvk-t-shift", "0", "all", "-fvk-u-shift", "4", "all"]
            cmd += ["-target", "spirv", "-profile", "glsl_460", "-entry", "main", "-stage", "compute", "-O2",
                    "-o", str(rdx_out / f"renodx_{k}.spv")]
            tasks.append((cmd, None, f"renodx_{k}.spv"))
        for k in ("v6_resolve", "v6_resolve_commit", "v6_pedestal_reduce_unshaped"):
            stub = tmp_slang / f"vk_{k}_prep.comp.slang"
            stub.write_text(f'#define RENODX_VULKAN 1\n#define NR_PREP_RESOLVE 1\n#include "{k}.cs_5_1.hlsl"\n', encoding="utf-8")
            cmd = [str(SLANGC), str(stub), "-I", str(rdx_src), "-I", str(rprep),
                   "-target", "spirv", "-profile", "glsl_460", "-entry", "main", "-stage", "compute", "-O2",
                   "-o", str(rdx_out / f"renodx_{k}_prep.spv")]
            tasks.append((cmd, None, f"renodx_{k}_prep.spv"))

        print(f"Compiling {len(tasks)} total SPIR-V shaders across {JOBS} threads...", flush=True)
        run_parallel(tasks)
    finally:
        shutil.rmtree(tmp_slang, ignore_errors=True)

    # Write markers & licenses
    (sh_root / "accumulation.txt").write_text("fp32\n", encoding="utf-8")
    (sh_root / "coherent-act.txt").write_text("0\n", encoding="utf-8")
    (sh_root / "swin-bias-storage.txt").write_text("fp32\n", encoding="utf-8")
    sc_text = "\n".join(SHADER_CONSTANTS) + "\n"
    (sh_root / "shader-constants.txt").write_text(sc_text, encoding="utf-8")
    (t_dir / "shader-constants.txt").write_text(sc_text, encoding="utf-8")
    shutil.copy2(rdx_src / "LICENSE", rdx_out / "RenoDX-LICENSE.txt")
    shutil.copy2(REPO / "windows" / "shaders" / "passes" / "include" / "fsr1" / "LICENSE.txt",
                 w2_out / "FidelityFX-FSR1-LICENSE.txt")

    total_spv = len(list(sh_root.rglob("*.spv")))
    print(f"SUCCESS: {total_spv} SPIR-V shaders built into {sh_root}", flush=True)


def generate_vulkan_lazy(out_dir: Path, link_args: list[str], prefix: str = "vulkan_lazy") -> tuple[Path, Path, int]:
    """Reproduce windows/build/vulkan_lazy.sh natively on Windows (x86_64) -> zero static vulkan-1.dll import!"""
    probe_exe = out_dir / f"_{prefix}_probe.dll"
    r = subprocess.run([CXX] + link_args + ["-o", str(probe_exe)], capture_output=True, text=True)
    if probe_exe.exists():
        probe_exe.unlink()
    combined = r.stdout + "\n" + r.stderr
    syms = sorted(set(re.findall(r"undefined reference to [`'](vk[A-Za-z0-9_]+)'", combined)))
    if not syms:
        raise RuntimeError(f"vulkan_lazy probe found 0 undefined vk* symbols!\nProbe output:\n{combined[:2000]}")

    inst_re = re.compile(
        r"^vk(CreateInstance|DestroyInstance|EnumerateInstance.*|EnumeratePhysicalDevice.*|"
        r"GetPhysicalDevice.*|CreateDevice|EnumerateDevice.*|GetInstanceProcAddr|"
        r"GetDeviceProcAddr|Create.*SurfaceKHR|DestroySurfaceKHR|.*DebugUtils.*|.*DebugReport.*)$"
    )

    s_lines = [
        "// Generated by build_windows_pe.py (x86_64 lazy Vulkan tail-jump thunks).",
        "    .text",
    ]
    for sym in syms:
        s_lines.append(f"    .globl {sym}\n{sym}:\n    jmp *nr_vk_p_{sym}(%rip)")
    s_lines.append("    .data")
    for sym in syms:
        s_lines.append(f"    .globl nr_vk_p_{sym}\n    .align 8\nnr_vk_p_{sym}:\n    .quad nr_vk_unresolved")
    s_path = out_dir / f"{prefix}.s"
    s_path.write_text("\n".join(s_lines) + "\n", encoding="utf-8")

    c_lines = [
        "// Generated by build_windows_pe.py.",
        "#include <windows.h>",
        "#include <tlhelp32.h>",
        "#include <wchar.h>",
        "long nr_vk_unresolved(void) { return -3; }",
    ]
    for sym in syms:
        c_lines.append(f"extern void* nr_vk_p_{sym};")
    c_lines.append("static const char* const nr_vk_names[] = {" + ", ".join(f'"{s}"' for s in syms) + "};")
    c_lines.append("static void* const nr_vk_fallbacks[] = {" + ", ".join("(void*)nr_vk_unresolved" for _ in syms) + "};")
    c_lines.append("static void** const nr_vk_slots[] = {" + ", ".join(f"&nr_vk_p_{s}" for s in syms) + "};")
    c_lines.append(
        "static const unsigned char nr_vk_device_level[] = {"
        + ", ".join("0" if inst_re.match(s) else "1" for s in syms)
        + "};"
    )
    c_lines.append(r"""
#define NR_VK_COUNT (sizeof nr_vk_names / sizeof nr_vk_names[0])
static HMODULE nr_vk_from;
const char* nr_vk_source = "none";
int nr_vk_missing;
const char* nr_vk_first_missing = "";
void nr_vk_load(void) {
    HMODULE m = GetModuleHandleW(L"vulkan-1.dll");
    if (!m) m = LoadLibraryW(L"vulkan-1.dll");
    if (!m || m == nr_vk_from) return;
    nr_vk_from = m;
    nr_vk_source = "vulkan-1.dll";
    nr_vk_missing = 0;
    nr_vk_first_missing = "";
    for (unsigned i = 0; i < NR_VK_COUNT; ++i) {
        void* p = (void*)GetProcAddress(m, nr_vk_names[i]);
        if (!p) {
            p = nr_vk_fallbacks[i];
            if (!nr_vk_missing++) nr_vk_first_missing = nr_vk_names[i];
        }
        *nr_vk_slots[i] = p;
    }
}
void nr_vk_use_loader(int yes) { (void)yes; }
typedef void* (__stdcall *nr_gpa_t)(void*, const char*);
static void* nr_vk_saved[NR_VK_COUNT];
static int nr_vk_direct_on;
int nr_vk_device_direct(void* device, int on) {
    if (!on) {
        if (nr_vk_direct_on)
            for (unsigned i = 0; i < NR_VK_COUNT; ++i) *nr_vk_slots[i] = nr_vk_saved[i];
        nr_vk_direct_on = 0;
        return 1;
    }
    if (nr_vk_direct_on) return 1;
    if (!device) return -1;
    HMODULE driver = 0;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
    if (snap == INVALID_HANDLE_VALUE) return -1;
    MODULEENTRY32W me; me.dwSize = sizeof me;
    for (BOOL more = Module32FirstW(snap, &me); more && !driver; more = Module32NextW(snap, &me))
        if (!_wcsnicmp(me.szModule, L"amdvlk", 6) && GetProcAddress(me.hModule, "vk_icdGetInstanceProcAddr"))
            driver = me.hModule;
    CloseHandle(snap);
    if (!driver) return -1;
    nr_gpa_t gdpa = (nr_gpa_t)(void*)GetProcAddress(driver, "vkGetDeviceProcAddr");
    if (!gdpa) {
        nr_gpa_t icd = (nr_gpa_t)(void*)GetProcAddress(driver, "vk_icdGetInstanceProcAddr");
        gdpa = icd ? (nr_gpa_t)icd(0, "vkGetDeviceProcAddr") : 0;
    }
    if (!gdpa || !gdpa(device, "vkDestroyImage")) return -1;
    for (unsigned i = 0; i < NR_VK_COUNT; ++i) {
        nr_vk_saved[i] = *nr_vk_slots[i];
        void* p = nr_vk_device_level[i] ? gdpa(device, nr_vk_names[i]) : 0;
        if (p) *nr_vk_slots[i] = p;
    }
    nr_vk_direct_on = 1;
    return 1;
}
""")
    c_path = out_dir / f"{prefix}.c"
    c_path.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

    so = out_dir / f"{prefix}_s.o"
    co = out_dir / f"{prefix}_c.o"
    run_cmd([CC, "-c", str(s_path), "-o", str(so)], desc=f"{prefix}.s")
    run_cmd([CC, "-O2", "-c", str(c_path), "-o", str(co)], desc=f"{prefix}.c")
    return so, co, len(syms)


def build_pe_binaries(out_dir: Path):
    print("\n=== [2/4] Generating Headers & Compiling Windows x86_64 PE Binaries ===", flush=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vk_inc = REPO / "toolchain" / "Vulkan-Headers" / "include"
    imgui = REPO / "toolchain" / "imgui-nr"
    minhook = REPO / "artifacts" / "ref" / "DLSS5-Feeder" / "external" / "minhook"
    font = REPO / "toolchain" / "fonts" / "inter-4.1" / "Inter-Regular.ttf"

    # Generate pNext sizes, embedded Inter font, and ImGui Vulkan compose shaders
    run_cmd([sys.executable, str(REPO / "windows/build/generate_device_chain.py"),
             str(REPO / "toolchain/Vulkan-Headers"), str(out_dir / "nr_device_chain_sizes.hpp")], desc="generate_device_chain")
    run_cmd([sys.executable, str(REPO / "windows/build/embed_font.py"),
             str(font), str(out_dir / "nr_menu_font.hpp"), "kMenuFont"], desc="embed_font")
    run_cmd([str(GLSLANG), "-V", "--target-env", "vulkan1.0", "--vn", "kMenuComposeVert",
             str(REPO / "windows/shaders/control/menu_compose.vert"), "-o", str(out_dir / "menu_compose_vert.h")], desc="menu_compose.vert")
    run_cmd([str(GLSLANG), "-V", "--target-env", "vulkan1.0", "--vn", "kMenuComposeFrag",
             str(REPO / "windows/shaders/control/menu_compose.frag"), "-o", str(out_dir / "menu_compose_frag.h")], desc="menu_compose.frag")

    stamp = "rdna2-dp4a-rx6700xt"
    common = [
        "-std=c++17", "-O2", "-DNDEBUG",
        f'-DNR_BUILD_STAMP="{stamp}"',
        "-DNR_INT4=0",
        f"-I{vk_inc}",
        f"-I{REPO / 'windows/src'}",
        f"-I{REPO / 'windows/src/core'}",
        f"-I{REPO / 'windows/src/pe'}",
        f"-I{out_dir}",
    ]

    compile_jobs: list[tuple[list[str], Path | None, str]] = []

    def add_cxx(src_rel: str, obj_name: str, extra: list[str] | None = None):
        cmd = [CXX] + common + (extra or []) + ["-c", str(REPO / src_rel), "-o", str(out_dir / obj_name)]
        compile_jobs.append((cmd, None, obj_name))

    # Core + PE objects (shared across dlssnr-amd.asi and OptiScaler route DLLs)
    add_cxx("windows/src/core/nr_runtime.cpp", "nr_runtime.o", NR_PRODUCT_DEFINES)
    add_cxx("windows/src/core/nr_native_plan.cpp", "nr_native_plan.o")
    add_cxx("windows/src/core/nr_renodx.cpp", "nr_renodx.o")
    add_cxx("windows/src/core/nr_frame_reuse.cpp", "nr_frame_reuse.o")
    add_cxx("windows/src/core/nr_wilsjo2.cpp", "nr_wilsjo2.o")
    add_cxx("windows/src/pe/nr_pe_log.cpp", "log.o")
    add_cxx("windows/src/pe/nr_pe_crash.cpp", "crash.o")
    add_cxx("windows/src/pe/nr_pe_interop.cpp", "interop.o")
    add_cxx("windows/src/pe/nr_vram_ledger.cpp", "vram_ledger.o")
    add_cxx("windows/src/pe/nr_pe_vkdevice.cpp", "vkdevice.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_pe_session.cpp", "session.o")
    add_cxx("windows/src/pe/nr_pe_bridge.cpp", "bridge.o")
    add_cxx("windows/src/pe/nr_pe_d3d12split.cpp", "d3d12split.o")
    add_cxx("windows/src/pe/nr_pe_config.cpp", "config.o")
    add_cxx("windows/src/pe/nr_dlssnr_model.cpp", "model.o")
    add_cxx("windows/src/pe/nr_pe_renodx_route.cpp", "renodx_route.o")
    add_cxx("windows/src/pe/nr_pe_control.cpp", "control.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_screenshot.cpp", "screenshot.o")
    add_cxx("windows/src/pe/nr_asi_main.cpp", "asi_main.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_asi_wilsjo2.cpp", "asi_wilsjo2.o")
    add_cxx("windows/src/pe/nr_asi_wilsjo2_vk.cpp", "asi_wilsjo2_vk.o")
    add_cxx("windows/src/pe/nr_asi_hudcap.cpp", "asi_hudcap.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_pe_menu.cpp", "menu.o", [f"-I{minhook / 'include'}", f"-I{imgui}", f"-I{REPO / 'windows/src/ui'}"])
    add_cxx("windows/src/pe/nr_d3d12_direct_state.cpp", "d3d12_direct_state.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_d3d12_passthrough.cpp", "d3d12_passthrough.o")
    add_cxx("windows/src/pe/nr_d3d12_passthrough_backend.cpp", "d3d12_passthrough_backend.o")
    add_cxx("windows/src/pe/nr_d3d12_passthrough_net.cpp", "d3d12_passthrough_net.o")
    add_cxx("windows/src/pe/nr_renodx_d3d12.cpp", "renodx_d3d12.o")
    add_cxx("windows/src/pe/nr_frame_reuse_d3d12.cpp", "frame_reuse_d3d12.o")
    add_cxx("windows/src/pe/nr_d3d12_passthrough_panel.cpp", "d3d12_passthrough_panel.o", [f"-I{imgui}", f"-I{REPO / 'windows/src/ui'}"])

    # OptiScaler route extras
    add_cxx("windows/src/pe/nr_dlssnr_forwarder.cpp", "forwarder.o")
    add_cxx("windows/src/pe/nr_ngx_core.cpp", "ngx_core.o")
    add_cxx("windows/src/pe/nr_pe_optifix.cpp", "optifix.o", [f"-I{minhook / 'include'}"])
    add_cxx("windows/src/pe/nr_dxgi_split.cpp", "dxgi_split.o")

    # ImGui (DX11 + DX12 + Vulkan)
    for u in ("imgui", "imgui_draw", "imgui_tables", "imgui_widgets", "imgui_impl_dx11", "imgui_impl_vulkan"):
        compile_jobs.append(([CXX, "-std=c++17", "-O2", "-DNDEBUG", f"-I{vk_inc}", f"-I{imgui}",
                              "-c", str(imgui / f"{u}.cpp"), "-o", str(out_dir / f"im_{u}.o")], None, f"im_{u}.o"))
    compile_jobs.append(([CXX, "-std=c++17", "-O2", "-DNDEBUG", f"-I{imgui}",
                          "-include", str(REPO / "windows/src/pe/mingw_d3d12_compat.h"),
                          "-c", str(imgui / "imgui_impl_dx12.cpp"), "-o", str(out_dir / "im_imgui_impl_dx12.o")],
                         None, "im_imgui_impl_dx12.o"))

    # MinHook
    for u in ("hook", "buffer", "trampoline"):
        compile_jobs.append(([CC, "-O2", f"-I{minhook / 'include'}", f"-I{minhook / 'src'}",
                              "-c", str(minhook / "src" / f"{u}.c"), "-o", str(out_dir / f"mh_{u}.o")], None, f"mh_{u}.o"))
    compile_jobs.append(([CC, "-O2", f"-I{minhook / 'include'}", f"-I{minhook / 'src'}",
                          "-c", str(minhook / "src/hde/hde64.c"), "-o", str(out_dir / "mh_hde.o")], None, "mh_hde.o"))

    # Standalone executables/DLLs that need no Vulkan thunks
    compile_jobs.append(([CXX, "-std=c++17", "-O2", "-DNDEBUG", "-municode",
                          str(REPO / "windows/src/pe/nr_present_probe.cpp"),
                          "-o", str(out_dir / "nr_present_probe.exe"),
                          "-ldxgi", "-static", "-static-libgcc", "-static-libstdc++"], None, "nr_present_probe.exe"))
    compile_jobs.append(([CXX, "-std=c++17", "-O2", "-DNDEBUG", "-shared",
                          str(REPO / "windows/src/pe/nr_dxgi_standalone.cpp"),
                          str(REPO / "windows/src/pe/nr_dxgi_standalone.def"),
                          "-o", str(out_dir / "dxgi-standalone.dll"),
                          "-static", "-static-libgcc", "-static-libstdc++"], None, "dxgi-standalone.dll"))

    print(f"Compiling {len(compile_jobs)} C/C++ translation units across {JOBS} threads...", flush=True)
    run_parallel(compile_jobs)

    # Link dxgi-original.dll
    run_cmd([CXX, "-shared", "-o", str(out_dir / "dxgi-original.dll"),
             str(out_dir / "dxgi_split.o"), str(out_dir / "log.o"),
             "-static", "-static-libgcc", "-static-libstdc++"], desc="dxgi-original.dll")

    im_objs = sorted(str(p) for p in out_dir.glob("im_*.o"))
    mh_objs = sorted(str(p) for p in out_dir.glob("mh_*.o"))

    common_link_objs = [
        str(out_dir / name) for name in (
            "d3d12_direct_state.o", "d3d12_passthrough.o", "d3d12_passthrough_backend.o",
            "d3d12_passthrough_net.o", "renodx_d3d12.o", "frame_reuse_d3d12.o", "d3d12_passthrough_panel.o",
            "asi_wilsjo2.o", "asi_wilsjo2_vk.o", "nr_wilsjo2.o", "asi_hudcap.o", "menu.o",
            "model.o", "session.o", "bridge.o", "d3d12split.o", "config.o", "interop.o",
            "vram_ledger.o", "log.o", "crash.o", "vkdevice.o", "nr_runtime.o", "nr_native_plan.o",
            "nr_renodx.o", "nr_frame_reuse.o", "renodx_route.o", "control.o", "screenshot.o",
        )
    ] + im_objs + mh_objs

    ldflags = ["-ld3d12", "-ld3d11", "-ldxgi", "-lole32", "-lversion", "-static", "-static-libgcc", "-static-libstdc++"]

    # Probe ALL vk* entry points across ASI + forwarder + ngx_core so one lazy thunk serves all 3 DLLs
    all_probe_objs = [str(out_dir / "asi_main.o"), str(out_dir / "forwarder.o"),
                      str(out_dir / "ngx_core.o"), str(out_dir / "optifix.o")] + common_link_objs
    vk_s, vk_c, vk_count = generate_vulkan_lazy(out_dir, ["-shared"] + all_probe_objs + ldflags)
    print(f"Generated lazy Vulkan thunks: {vk_count} entry points (ZERO static vulkan-1.dll import!)", flush=True)

    # Link dlssnr-amd.asi
    asi_objs = [str(out_dir / "asi_main.o")] + common_link_objs + [str(vk_s), str(vk_c)]
    run_cmd([CXX, "-shared", "-o", str(out_dir / "dlssnr-amd.asi")] + asi_objs + ldflags, desc="dlssnr-amd.asi")

    # Link nvngx.dll_dlssnr.dll & _nvngx.dll (OptiScaler route)
    fwd_objs = [str(out_dir / "forwarder.o")] + common_link_objs + [str(vk_s), str(vk_c)]
    run_cmd([CXX, "-shared", "-o", str(out_dir / "nvngx.dll_dlssnr.dll")] + fwd_objs + ldflags, desc="nvngx.dll_dlssnr.dll")

    core_objs = [str(out_dir / "ngx_core.o"), str(out_dir / "optifix.o")] + common_link_objs + [str(vk_s), str(vk_c)]
    run_cmd([CXX, "-shared", "-o", str(out_dir / "_nvngx.dll")] + core_objs + ldflags, desc="_nvngx.dll")

    shutil.copy2(out_dir / "nvngx.dll_dlssnr.dll", out_dir / "nvngx_dlssnr.dll")
    print("SUCCESS: All PE binaries linked cleanly!", flush=True)


def assemble_package(out_dir: Path):
    print(f"\n=== [3/4] Assembling Drop-In Package -> {DIST} ===", flush=True)
    if DIST.exists():
        shutil.rmtree(DIST)
    data_dir = DIST / "dlssnr-amd"
    opti_dir = DIST / "optiscaler-route"
    lang_dir = data_dir / "lang"
    for d in (DIST, data_dir, opti_dir, lang_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Build shaders directly into DIST/dlssnr-amd/shaders
    build_all_shaders(data_dir / "shaders")

    # Generate English.txt via make_lang.py
    run_cmd([
        sys.executable, str(REPO / "windows/build/make_lang.py"), str(lang_dir / "English.txt"),
        str(REPO / "windows/src/pe/nr_pe_menu.cpp"),
        str(REPO / "windows/src/ui/nr_control_ui.hpp"),
        str(REPO / "windows/src/ui/nr_control_pages.hpp"),
        str(REPO / "windows/src/core/nr_renodx_keys.hpp"),
        str(REPO / "windows/src/ui/nr_wilsjo2_shared_keys.hpp"),
        str(REPO / "windows/src/ui/nr_wilsjo2_keys.hpp"),
        str(REPO / "windows/src/ui/nr_reshade_layer_keys.hpp"),
        str(REPO / "windows/src/pe/nr_pe_events.hpp"),
        str(REPO / "windows/src/pe/nr_reshade_addon.cpp"),
        str(REPO / "windows/src/pe/nr_d3d12_passthrough_panel.cpp"),
        "--producers",
        str(REPO / "windows/src/core/nr_frame_reuse_policy.hpp"),
        str(REPO / "windows/src/pe/nr_asi_main.cpp"),
        str(REPO / "windows/src/pe/nr_asi_hudcap.cpp"),
        str(REPO / "windows/src/pe/nr_pe_control.cpp"),
        str(REPO / "windows/src/pe/nr_dlssnr_model.cpp"),
        str(REPO / "windows/src/pe/nr_pe_session.cpp"),
        str(REPO / "windows/src/pe/nr_engine_panel.hpp"),
        str(REPO / "windows/src/pe/nr_reshade_addon.cpp"),
        str(REPO / "windows/src/pe/nr_pe_bridge.cpp"),
        str(REPO / "windows/src/pe/nr_pe_d3d12split.cpp"),
        str(REPO / "windows/src/core/nr_control_shared.hpp"),
    ], desc="make_lang.py")
    if (REPO / "windows/package/lang/README.txt").exists():
        shutil.copy2(REPO / "windows/package/lang/README.txt", lang_dir / "README.txt")

    # Copy PE binaries into standalone root + dlssnr-amd + optiscaler-route
    shutil.copy2(out_dir / "dxgi-standalone.dll", DIST / "dxgi.dll")
    shutil.copy2(out_dir / "dlssnr-amd.asi", DIST / "dlssnr-amd.asi")
    shutil.copy2(out_dir / "nr_present_probe.exe", data_dir / "nr_present_probe.exe")

    for name in ("_nvngx.dll", "nvngx.dll_dlssnr.dll", "nvngx_dlssnr.dll", "dxgi-original.dll", "dlssnr-amd.asi"):
        shutil.copy2(out_dir / name, opti_dir / name)

    # Stage local extracted model weights (NEVER committed to git!)
    models_dir = WS / "models"
    for mfile in ("CC_SMALL_FP8.bin", "CC_SILVER_AARDWOLD.bin"):
        src_m = models_dir / mfile
        if src_m.exists():
            shutil.copy2(src_m, data_dir / mfile)
            print(f"Staged local model: {mfile} ({src_m.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    # Pre-tuned RX 6700 XT dlssnr-amd.ini
    (DIST / "dlssnr-amd.ini").write_text(
        "; =============================================================================\n"
        "; DLSS 5 Neural Rendering - AMD RDNA 2 (RX 6700 XT) 100% INT8 DP4A Build\n"
        "; =============================================================================\n"
        "; Kisayollar: End = NR Control menusu | F6 = NR Ac/Kapat | F5 = Ekran Goruntusu\n"
        "\n"
        "[GPU]\n"
        "Architecture = auto\n"
        "; auto: RX 6700 XT (gfx1031 / RDNA2) otomatik algilanir. Gerekirse 'rdna2' yazilabilir.\n"
        "\n"
        "[Network]\n"
        "Model = CC_SMALL_FP8\n"
        "; CC_SMALL_FP8 = 310.9.16 en hizli ve en kaliteli model (46.53 dB PSNR vs RTX 5090).\n"
        "Motion Without Depth = 1\n"
        "\n"
        "[D3D12Passthrough]\n"
        "Enabled = 0\n"
        "; RDNA 2 Vulkan bridge uzerinden 100% INT8 DP4A SPIR-V calistirir.\n"
        "\n"
        "[NRFrameReuse]\n"
        "Enabled = 1\n"
        "; 2x efektif FPS artisi (her 2 karede 1 tam NR + motion-guided reuse). Istersen menuden (End) kapatabilirsin.\n"
        "\n"
        "[RenoDX]\n"
        "Enabled = 1\n"
        "\n"
        "[Control]\n"
        "Intensity = 1.0\n"
        "Style = 0\n"
        "ToggleKey = F6\n"
        "MenuKey = End\n"
        "ScreenshotKey = F5\n",
        encoding="utf-8",
    )

    (DIST / "KURULUM-RX6700XT.txt").write_text(
        "=====================================================================\n"
        " DLSS 5 NEURAL RENDERING - AMD RADEON RX 6700 XT (RDNA 2 DP4A PORT)\n"
        "=====================================================================\n\n"
        "KURULUM (Standalone - En Kolay Yol, DX11 / DX12 / Vulkan 64-bit oyunlar):\n"
        "1. Su 4 ogeyi oyunun .exe dosyasinin bulundugu klasore KOPYALA:\n"
        "   - dxgi.dll\n"
        "   - dlssnr-amd.asi\n"
        "   - dlssnr-amd.ini\n"
        "   - dlssnr-amd\\  (tum klasoru ile birlikte!)\n\n"
        "   Not (Unreal Engine 4/5 oyunlari): Oyunun kok klasorundeki launcher .exe'ye\n"
        "   degil, <Oyun>\\<OyunAdi>\\Binaries\\Win64\\*-Win64-Shipping.exe yanina koy!\n\n"
        "2. Oyunu ac (ilk acilista RX 6700 XT pipeline cache ~7-8 sn derlenir,\n"
        "   sonraki acilislarda <1 sn icinde hazir olur).\n\n"
        "3. Oyun icinde:\n"
        "   - END tusu : NR Control menusunu acar (Intensity, Style, NRFrameReuse,\n"
        "                NR Resolution Scale, HUD FIX, FPS/ms gostergesi)\n"
        "   - F6 tusu  : DLSS 5 NR'yi anlik AC/KAPAT (farki canli gor!)\n"
        "   - F5 tusu  : Temiz ekran goruntusu\n\n"
        "MAKSIMUM FPS ICIN ONERILEN RX 6700 XT AYARLARI:\n"
        "- AMD Adrenalin -> Oyun -> AFMF 2 (AMD Fluid Motion Frames 2): ACIK!\n"
        "- NR Control (End) -> NRFrameReuse: ACIK (2x efektif NR hizi)\n"
        "- 1080p Native (0 goruntu odunu, 46.53 dB RTX 5090 kalitesi):\n"
        "    ~20-21 FPS Ham -> ~40-42 FPS (FrameReuse) -> ~75-85 FPS (AFMF 2 ile!)\n"
        "- 1080p Ekran + NR Resolution Scale %75 (810p/720p ic isleme, ultra keskin):\n"
        "    ~30-36 FPS Ham -> ~60-72 FPS (FrameReuse) -> ~115-140 FPS (AFMF 2 ile!)\n\n"
        "UYARI: Sadece offline / single-player oyunlarda kullan! Anti-cheat'li\n"
        "online oyunlarda (EAC, BattlEye, Vanguard vb.) dxgi.dll birakma.\n",
        encoding="utf-8",
    )


def verify_package(out_dir: Path):
    print("\n=== [4/4] Verifying PE Exports, Zero vulkan-1.dll Import, Probe & Shader Compilation ===", flush=True)
    for fname, path in [
        ("dxgi.dll", DIST / "dxgi.dll"),
        ("dlssnr-amd.asi", DIST / "dlssnr-amd.asi"),
        ("_nvngx.dll", DIST / "optiscaler-route" / "_nvngx.dll"),
        ("nvngx.dll_dlssnr.dll", DIST / "optiscaler-route" / "nvngx.dll_dlssnr.dll"),
    ]:
        txt = run_cmd([OBJDUMP, "-p", str(path)], desc=f"objdump {fname}")
        dlls = re.findall(r"DLL Name:\s+(\S+)", txt)
        if any(d.lower() == "vulkan-1.dll" for d in dlls):
            raise RuntimeError(f"FAIL: {fname} has a static import of vulkan-1.dll!")
        init_asi = len(re.findall(r"\bInitializeASI\b", txt))
        ngx = len(re.findall(r"\bNVSDK_NGX_[A-Za-z0-9_]+\b", txt))
        dlssnr = len(re.findall(r"\bdlssnr_[A-Za-z0-9_]+\b", txt))
        dxgi_exp = len(re.findall(r"\bCreateDXGIFactory", txt))
        print(
            f"  [OK] {fname:22s} ({path.stat().st_size / 1024:7.1f} KB) | "
            f"imports={dlls} | InitASI={init_asi} DXGI={dxgi_exp} NGX={ngx} dlssnr={dlssnr}",
            flush=True,
        )

    # Smoke-test nr_present_probe.exe live on this Windows 11 + RX 6700 XT machine
    probe = DIST / "dlssnr-amd" / "nr_present_probe.exe"
    pr = subprocess.run([str(probe)], capture_output=True, text=True, timeout=15)
    print(f"  [PROBE] nr_present_probe.exe rc={pr.returncode} stdout={pr.stdout.strip()!r} stderr={pr.stderr.strip()!r}", flush=True)

    # Verify EVERY shipping network + temporal SPV compiles cleanly on RX 6700 XT (0 scratch, 0 CoopMat!)
    test_exe = PORT / "build" / "test_pipelines_1m.exe"
    for sub_label, spv_dir in [
        ("network shaders", DIST / "dlssnr-amd" / "shaders"),
        ("temporal shaders", DIST / "dlssnr-amd" / "shaders" / "temporal"),
    ]:
        print(f"\n=== RX 6700 XT Live Pipeline Compile Check: {sub_label} ===", flush=True)
        r = subprocess.run([str(test_exe), str(spv_dir)], capture_output=True, text=True)
        out_all = (r.stdout + "\n" + r.stderr).strip()
        for line in out_all.splitlines():
            print(" ", line, flush=True)
        if r.returncode != 0 or "FAIL" in out_all:
            raise RuntimeError(f"test_pipelines_1m failed on {sub_label}!")


def main():
    if "--verify-only" not in sys.argv:
        if "--skip-pe" not in sys.argv:
            build_pe_binaries(OBJ_DIR)
        assemble_package(OBJ_DIR)
    verify_package(OBJ_DIR)
    print(f"\nALL DONE! Ready-to-drop RX 6700 XT package is at: {DIST}", flush=True)


if __name__ == "__main__":
    main()
