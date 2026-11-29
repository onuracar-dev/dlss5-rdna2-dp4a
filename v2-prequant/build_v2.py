#!/usr/bin/env python3
"""Build all v2 Pre-Quantized INT8 DP4A SPIR-V shaders (62 SPVs) + C++ benchmark & pipeline inspector.

100% CPU-only build. Resolves paths cleanly via environment variables or repo-relative defaults:
  DLSSNR_AMD_DIR      Path to TheAutomatic/DLSSNR-AMD checkout (010-dev + RDNA2 v1 & v2 patches)
                      Default: <repo_root>/DLSSNR-AMD or <repo_root>/../DLSSNR-AMD
  GLSLANG             Path to glslang.exe / glslangValidator.exe (default: PATH / VULKAN_SDK)
  VULKAN_HEADERS_INC  Path to Vulkan-Headers include dir (default: VULKAN_SDK/Include)
  CXX / CC            MinGW-w64 g++ / gcc (default: g++ / gcc)

Usage:
  python v2-prequant/build_v2.py [--shaders-only]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

V2 = Path(__file__).resolve().parent
REPO_ROOT = V2.parent
SH_SRC = V2 / "shaders"
SH_UTIL = REPO_ROOT / "shaders" / "rdna2_util"
SRC = V2 / "src"
BUILD = V2 / "build"
DIST = V2 / "dist"
SH_OUT = DIST / "dlssnr-amd" / "shaders"


def find_dlssnr_repo() -> Path:
    env = os.environ.get("DLSSNR_AMD_DIR") or os.environ.get("DLSS5_REPO_DIR")
    candidates = ([Path(env)] if env else []) + [
        REPO_ROOT / "DLSSNR-AMD",
        REPO_ROOT.parent / "DLSSNR-AMD",
    ]
    for c in candidates:
        if (c / "windows" / "src" / "core").is_dir():
            return c
    return candidates[0]


def find_glslang() -> str:
    env = os.environ.get("GLSLANG")
    if env and Path(env).is_file():
        return env
    for name in ("glslang", "glslang.exe", "glslangValidator", "glslangValidator.exe"):
        found = shutil.which(name)
        if found:
            return found
    vksdk = os.environ.get("VULKAN_SDK", "")
    if vksdk:
        for name in ("glslang.exe", "glslangValidator.exe"):
            p = Path(vksdk) / "Bin" / name
            if p.is_file():
                return str(p)
    local_tc = REPO_ROOT.parent / "toolchain" / "glslang" / "bin" / "glslang.exe"
    if local_tc.is_file():
        return str(local_tc)
    raise FileNotFoundError("glslang / glslangValidator not found. Set GLSLANG or add Vulkan SDK Bin to PATH.")


def find_vk_include() -> Path:
    env = os.environ.get("VULKAN_HEADERS_INC")
    if env and Path(env).is_dir():
        return Path(env)
    vksdk = os.environ.get("VULKAN_SDK", "")
    if vksdk and (Path(vksdk) / "Include" / "vulkan" / "vulkan.h").is_file():
        return Path(vksdk) / "Include"
    local_tc = REPO_ROOT.parent / "toolchain" / "Vulkan-Headers" / "include"
    if local_tc.is_dir():
        return local_tc
    raise FileNotFoundError("Vulkan-Headers include dir not found. Set VULKAN_HEADERS_INC or VULKAN_SDK.")


CXX = os.environ.get("CXX", "g++")
CC = os.environ.get("CC", "gcc")
JOBS = max(2, os.cpu_count() or 6)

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


def run_cmd(cmd: list[str], desc: str = ""):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"FAILED ({desc or cmd[0]}):\nCMD: {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        )
    return r.stdout


def run_parallel(tasks: list[tuple[list[str], str]]):
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        futs = [pool.submit(run_cmd, cmd, desc) for cmd, desc in tasks]
        for f in futs:
            f.result()


def build_shaders(repo: Path, glslang: str):
    print("\n=== [1/3] Compiling v2 Pre-Quantized INT8 DP4A SPIR-V Shaders ===", flush=True)
    if SH_OUT.exists():
        shutil.rmtree(SH_OUT)
    for sub in ("", "runtime", "temporal"):
        (SH_OUT / sub).mkdir(parents=True, exist_ok=True)

    inc_util = str(SH_UTIL / "include")
    inc_win_r4 = str(repo / "windows" / "shaders" / "rdna4" / "include")
    inc_win_passes = str(repo / "windows" / "shaders" / "passes" / "include")
    # SH_SRC comes first so v2's 5-op packed u16vec2 e4m3_emul.glsl overrides v1!
    dp4a_incs = [str(SH_SRC), inc_util, inc_win_r4, inc_win_passes]

    tasks: list[tuple[list[str], str]] = []

    def add_glsl(src: Path, out: Path, defs: list[str], incs: list[str], env_ver: str = "vulkan1.3"):
        cmd = [glslang, "-V", "--target-env", env_ver]
        for inc in incs:
            cmd.append(f"-I{inc}")
        for d in defs:
            cmd.append(f"-D{d}")
        cmd += [str(src), "-o", str(out)]
        tasks.append((cmd, out.name))

    # Attention
    add_glsl(
        SH_SRC / "attn_dp4a.comp",
        SH_OUT / "g_attn.spv",
        ["NR_COHERENT_ACT=0", "NR_ATTN_WPAIR=0", "NR_ATTN_REMAP=0", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )

    # ViT Attention
    for name in ("vitattn", "vitattnnobda"):
        add_glsl(
            SH_SRC / "vitattn_dp4a.comp",
            SH_OUT / f"g_{name}.spv",
            ["NR_COHERENT_ACT=0", "NR_C=1024", "NR_HEADS=32", "NR_QT=32", "NR_TCHAIN=0", "NR_PUSH_BDA=1"],
            dp4a_incs,
        )

    # FFWD3
    add_glsl(
        SH_SRC / "ffwd3_dp4a.comp",
        SH_OUT / "g_ffwd3.spv",
        ["NR_COHERENT_ACT=0", "NR_FFWD_WGW=4", "NR_FFWD_GMAJOR=1", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )
    add_glsl(
        SH_SRC / "ffwd3_dp4a.comp",
        SH_OUT / "g_ffwd3w.spv",
        ["NR_COHERENT_ACT=0", "NR_FFWD_WGW=4", "NR_FFWD_FM=2", "NR_FFWD_GMAJOR=1", "NR_GEMM_REMAP_PC=1", "NR_TCHAIN=0"],
        dp4a_incs,
    )

    # All 14 GEMM 1x1 variants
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
        add_glsl(
            SH_SRC / "gemm1x1_dp4a.comp",
            SH_OUT / f"g_{name}.spv",
            ["NR_COHERENT_ACT=0", "NR_TCHAIN=0", "NR_PUSH_BDA=1"] + defs,
            dp4a_incs,
        )

    # All C=32 Swin variants
    c32_base = ["NR_COHERENT_ACT=0", "NR_KSWAP=0", "NR_TCHAIN=0", "NR_C=32", "NR_HEADS=1"]
    c32_specs = {
        "fswin32":                      [],
        "fswin32t":                     [],
        "fswin32nh":                    ["NR_EXP_NOHI=1"],
        "fswin32nht":                   ["NR_EXP_NOHI=1"],
        "fswinds32":                    ["NR_POOL_F16"],
        "fswindsp32":                   ["NR_POOL_F16", "NR_DS_PROJECT"],
        "fswindsp32nh":                 ["NR_POOL_F16", "NR_DS_PROJECT", "NR_EXP_NOHI=1"],
        "fswinfusedup32":               ["NR_FUSED_UPS_BLEND", "NR_FUSED_UPS_PROJECT"],
        "fswinfusedup32nh":             ["NR_FUSED_UPS_BLEND", "NR_FUSED_UPS_PROJECT", "NR_EXP_NOHI=1"],
        "fswinimagepreds32":            ["NR_POOL_F16", "NR_FUSED_IMAGE_INPUT", "NR_NOISE_FIELD=1"],
        "fswinimagepreds32nh":          ["NR_POOL_F16", "NR_FUSED_IMAGE_INPUT", "NR_NOISE_FIELD=1", "NR_EXP_NOHI=1"],
        "fswinimagepost32":             ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1"],
        "fswinimagepost32_grade":       ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1", "NR_STYLE_GRADE=1"],
        "fswinimagepost32_grade_accel": ["NR_FUSED_POST_BLEND", "NR_FUSED_IMAGE_OUTPUT", "NR_POST_ALPHA=1", "NR_OUT0_NOFORMAT=1", "NR_POST_NO_OUT1=1", "NR_STYLE_GRADE=2"],
    }
    for name, defs in c32_specs.items():
        add_glsl(SH_SRC / "fswin32_dp4a.comp", SH_OUT / f"g_{name}.spv", c32_base + defs, dp4a_incs)

    # All Wide Swin variants (C=64, 128, 256)
    wide_base = ["NR_COHERENT_ACT=0", "NR_KSWAP=0", "NR_TCHAIN=0"]
    for c, h in ((64, 2), (128, 4), (256, 8)):
        ch = [f"NR_C={c}", f"NR_HEADS={h}"]
        add_glsl(SH_SRC / "fswin_wide_dp4a.comp", SH_OUT / f"g_fswin{c}.spv",        wide_base + ch, dp4a_incs)
        add_glsl(SH_SRC / "fswin_wide_dp4a.comp", SH_OUT / f"g_fswinds{c}.spv",      wide_base + ch + ["NR_POOL_F16"], dp4a_incs)
        add_glsl(SH_SRC / "fswin_wide_dp4a.comp", SH_OUT / f"g_fswindsp{c}.spv",     wide_base + ch + ["NR_POOL_F16", "NR_DS_PROJECT"], dp4a_incs)
        add_glsl(SH_SRC / "fswin_wide_dp4a.comp", SH_OUT / f"g_fswinfusedup{c}.spv", wide_base + ch + ["NR_FUSED_UPS_BLEND", "NR_WIDE_UPS_PROJECT"], dp4a_incs)

    # 4 Utility shaders
    add_glsl(SH_UTIL / "decoder_upsample.comp", SH_OUT / "g_decups.spv",    ["NR_DECUPS_VEC=16", "NR_COHERENT_ACT=0"], [inc_util, inc_win_passes])
    add_glsl(SH_UTIL / "noise_field.comp",      SH_OUT / "g_noisefield.spv", [], [inc_util])
    add_glsl(SH_UTIL / "repack_tokens.comp",    SH_OUT / "g_repack.spv",    ["NR_REPACK_VEC=1", "NR_COHERENT_ACT=0"], [inc_util])
    add_glsl(SH_UTIL / "upsample_view.comp",    SH_OUT / "g_upsview.spv",   ["NR_UPSVIEW_VEC=1", "NR_COHERENT_ACT=0"], [inc_util])

    # Temporal + motion + runtime passes
    t_dir = SH_OUT / "temporal"
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_pre_fp32.spv", c32_base + c32_specs["fswinimagepreds32"] + ["NR_TEMPORAL=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_pre_fp32nh.spv", c32_base + c32_specs["fswinimagepreds32nh"] + ["NR_TEMPORAL=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32_grade.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_STYLE_GRADE=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32_grade_accel.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_STYLE_GRADE=2"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16_grade.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1", "NR_STYLE_GRADE=1"], dp4a_incs)
    add_glsl(SH_SRC / "fswin32_dp4a.comp", t_dir / "temporal_post_fp32h16_grade_accel.spv", c32_base + c32_specs["fswinimagepost32"] + ["NR_TEMPORAL_HISTORY=1", "NR_HIST_F16=1", "NR_STYLE_GRADE=2"], dp4a_incs)

    win_passes = repo / "windows" / "shaders" / "passes"
    if win_passes.is_dir():
        for m in ("motion_luma", "motion_estimate"):
            add_glsl(win_passes / f"{m}.comp", t_dir / f"{m}.spv", [], [inc_win_passes])
        for rt in ("runtime_alpha", "runtime_depth", "runtime_blit"):
            add_glsl(win_passes / f"{rt}.comp", SH_OUT / "runtime" / f"{rt}.spv", [], [inc_win_passes])

    print(f"Compiling {len(tasks)} SPIR-V shaders across {JOBS} threads...", flush=True)
    run_parallel(tasks)

    (SH_OUT / "accumulation.txt").write_text("fp32\n", encoding="utf-8")
    (SH_OUT / "coherent-act.txt").write_text("0\n", encoding="utf-8")
    (SH_OUT / "swin-bias-storage.txt").write_text("fp32\n", encoding="utf-8")
    (SH_OUT / "int8-weights.txt").write_text("1\n", encoding="utf-8")
    sc_text = "\n".join(SHADER_CONSTANTS) + "\n"
    (SH_OUT / "shader-constants.txt").write_text(sc_text, encoding="utf-8")
    (t_dir / "shader-constants.txt").write_text(sc_text, encoding="utf-8")
    print(f"SUCCESS: {len(tasks)} SPIR-V shaders compiled into {SH_OUT}", flush=True)


def generate_vk_lazy(out_dir: Path, objs: list[str], ldflags: list[str]) -> tuple[Path, Path]:
    probe = out_dir / "_vk_probe.exe"
    r = subprocess.run([CXX] + objs + ldflags + ["-o", str(probe)], capture_output=True, text=True)
    if probe.exists():
        probe.unlink()
    combined = r.stdout + "\n" + r.stderr
    syms = sorted(set(re.findall(r"undefined reference to [`'](vk[A-Za-z0-9_]+)'", combined)))
    if not syms:
        raise RuntimeError(f"vk lazy probe found 0 vk* syms:\n{combined[:2000]}")
    s_lines = ["    .text"]
    for sym in syms:
        s_lines.append(f"    .globl {sym}\n{sym}:\n    jmp *nr_vk_p_{sym}(%rip)")
    s_lines.append("    .data")
    for sym in syms:
        s_lines.append(f"    .globl nr_vk_p_{sym}\n    .align 8\nnr_vk_p_{sym}:\n    .quad nr_vk_unresolved")
    s_path = out_dir / "vk_lazy.s"
    s_path.write_text("\n".join(s_lines) + "\n", encoding="utf-8")

    c_lines = [
        "#include <windows.h>",
        "long nr_vk_unresolved(void) { return -3; }",
    ]
    for sym in syms:
        c_lines.append(f"extern void* nr_vk_p_{sym};")
    c_lines.append("static const char* const nr_vk_names[] = {" + ", ".join(f'"{s}"' for s in syms) + "};")
    c_lines.append("static void** const nr_vk_slots[] = {" + ", ".join(f"&nr_vk_p_{s}" for s in syms) + "};")
    c_lines.append("""
const char* nr_vk_source = "none";
int nr_vk_missing = 0;
const char* nr_vk_first_missing = "";
void nr_vk_load(void) {
    HMODULE m = GetModuleHandleW(L"vulkan-1.dll");
    if (!m) m = LoadLibraryW(L"vulkan-1.dll");
    if (!m) return;
    nr_vk_source = "vulkan-1.dll";
    for (unsigned i = 0; i < (unsigned)(sizeof(nr_vk_names)/sizeof(nr_vk_names[0])); ++i) {
        void* p = (void*)GetProcAddress(m, nr_vk_names[i]);
        *nr_vk_slots[i] = p ? p : (void*)nr_vk_unresolved;
    }
}
void nr_vk_use_loader(int yes) { (void)yes; }
int nr_vk_device_direct(void* device, int on) { (void)device; (void)on; return 0; }
""")
    c_path = out_dir / "vk_lazy.c"
    c_path.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
    so = out_dir / "vk_lazy_s.o"
    co = out_dir / "vk_lazy_c.o"
    run_cmd([CC, "-c", str(s_path), "-o", str(so)], "vk_lazy.s")
    run_cmd([CC, "-O2", "-c", str(c_path), "-o", str(co)], "vk_lazy.c")
    print(f"Generated lazy Vulkan thunks: {len(syms)} symbols", flush=True)
    return so, co


def build_cpp(repo: Path, vk_inc: Path):
    print("\n=== [2/3] Compiling inspect_pipelines.exe & bench_v2.exe ===", flush=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    run_cmd([
        CXX, "-std=c++20", "-O2", "-DNDEBUG",
        f"-I{vk_inc}",
        str(SRC / "inspect_pipelines.cpp"),
        "-o", str(BUILD / "inspect_pipelines.exe"),
        "-static", "-static-libgcc", "-static-libstdc++",
    ], "inspect_pipelines.exe")
    print("Built inspect_pipelines.exe", flush=True)

    # Use v2-patched nr_runtime.cpp / nr_graph.cpp (either in v2-prequant/src or patched DLSSNR-AMD)
    rt_cpp = (SRC / "nr_runtime.cpp") if (SRC / "nr_runtime.cpp").is_file() else (repo / "windows" / "src" / "core" / "nr_runtime.cpp")
    if "g_v2_prof" not in rt_cpp.read_text(encoding="utf-8", errors="ignore"):
        raise RuntimeError(
            f"{rt_cpp} does not contain the v2 pre-quantized INT8 host changes.\n"
            "Apply both patches to your DLSSNR-AMD (010-dev) checkout first:\n"
            "  git -C DLSSNR-AMD apply <repo>/patches/dlssnr-amd-rdna2-windows.patch\n"
            "  git -C DLSSNR-AMD apply <repo>/v2-prequant/src/v2_prequant_host.patch"
        )
    common = [
        "-std=c++17", "-O2", "-DNDEBUG",
        '-DNR_BUILD_STAMP="rdna2-dp4a-v2-int8"',
        "-DNR_INT4=0",
        f"-I{SRC}",
        f"-I{vk_inc}",
        f"-I{repo / 'windows/src'}",
        f"-I{repo / 'windows/src/core'}",
        f"-I{repo / 'windows/src/pe'}",
    ]
    jobs = [
        ([CXX] + common + NR_PRODUCT_DEFINES + ["-c", str(rt_cpp), "-o", str(BUILD / "nr_runtime.o")], "nr_runtime.o"),
        ([CXX] + common + ["-c", str(repo / "windows/src/core/nr_native_plan.cpp"), "-o", str(BUILD / "nr_native_plan.o")], "nr_native_plan.o"),
        ([CXX] + common + ["-c", str(repo / "windows/src/pe/nr_vram_ledger.cpp"), "-o", str(BUILD / "vram_ledger.o")], "vram_ledger.o"),
        ([CXX] + common + ["-c", str(repo / "windows/src/pe/nr_pe_log.cpp"), "-o", str(BUILD / "log.o")], "log.o"),
        ([CXX] + common + ["-c", str(SRC / "bench_v2.cpp"), "-o", str(BUILD / "bench_v2.o")], "bench_v2.o"),
    ]
    run_parallel(jobs)

    objs = [str(BUILD / f) for f in ("bench_v2.o", "nr_runtime.o", "nr_native_plan.o", "vram_ledger.o", "log.o")]
    ldflags = ["-static", "-static-libgcc", "-static-libstdc++"]
    vk_s, vk_c = generate_vk_lazy(BUILD, objs, ldflags)
    run_cmd([CXX] + objs + [str(vk_s), str(vk_c)] + ldflags + ["-o", str(BUILD / "bench_v2.exe")], "bench_v2.exe")
    print("Built bench_v2.exe cleanly!", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="Build all 62 v2 Pre-Quantized INT8 DP4A SPIR-V shaders + inspect_pipelines.exe & bench_v2.exe."
    )
    ap.add_argument(
        "--shaders-only",
        action="store_true",
        help="Compile only the 62 SPIR-V shaders + metadata into v2-prequant/dist/ (skip C++ tools).",
    )
    args = ap.parse_args()

    repo = find_dlssnr_repo()
    if not (repo / "windows" / "src" / "core").is_dir():
        raise FileNotFoundError(
            f"Upstream DLSSNR-AMD checkout not found at {repo}.\n"
            "Clone TheAutomatic/DLSSNR-AMD (branch 010-dev), apply patches/dlssnr-amd-rdna2-windows.patch "
            "and v2-prequant/src/v2_prequant_host.patch, then set DLSSNR_AMD_DIR=<path>."
        )
    glslang = find_glslang()
    build_shaders(repo, glslang)
    if not args.shaders_only:
        vk_inc = find_vk_include()
        build_cpp(repo, vk_inc)
    print("\n=== [3/3] v2 Pre-Quantized INT8 CPU Build COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
