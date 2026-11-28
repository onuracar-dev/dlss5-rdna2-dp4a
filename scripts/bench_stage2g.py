import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

WS = Path(r"c:\Users\onura\Desktop\dosyalar\dlss-5-amd")
PORT = WS / "rdna2-port"
BUILD = PORT / "build"
GLSLANG = WS / "toolchain" / "glslang" / "bin" / "glslang.exe"
DP4A_DIR = PORT / "shaders" / "rdna2_dp4a"
INC1 = str(PORT / "shaders" / "rdna2" / "include")
INC2 = str(PORT / "shaders" / "passes" / "include")
INC3 = str(WS / "DLSSNR-AMD" / "windows" / "shaders" / "rdna4" / "include")


def comp(src: Path, name: str, defs: list[str], out: Path):
    cmd = (
        [str(GLSLANG), "-V", "--target-env", "vulkan1.3", f"-I{INC1}", f"-I{INC2}", f"-I{INC3}"]
        + [f"-D{d}" for d in defs]
        + [str(src), "-o", str(out)]
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"glslang failed on {name}:\n{r.stdout}{r.stderr}")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.99 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def main():
    base_inst = BUILD / "inst-small-stage2e"
    sc_txt = (base_inst / "dlssnr-amd" / "shaders" / "shader-constants.txt").read_text(encoding="utf-8")
    has_kswap = "kswap 1" in sc_txt
    print("Base inst-small-stage2e has kswap 1:", has_kswap, flush=True)

    out_inst = BUILD / "inst-small-stage2g"
    if out_inst.exists():
        shutil.rmtree(out_inst)
    shutil.copytree(base_inst, out_inst)
    sh_dir = out_inst / "dlssnr-amd" / "shaders"

    tmp_spv = BUILD / "tmp_stage2g"
    if tmp_spv.exists():
        shutil.rmtree(tmp_spv)
    tmp_spv.mkdir(parents=True)

    table = json.loads((PORT / "shaders" / "rdna2" / "pipelines.json").read_text(encoding="utf-8"))
    kswap_def = "NR_KSWAP=1" if has_kswap else "NR_KSWAP=0"

    jobs = []
    for name, e in table["pipelines"].items():
        defs = list(e["defines"])
        src = None
        if name.startswith("gemm"):
            src = DP4A_DIR / "gemm1x1_dp4a.comp"
        elif name in ("ffwd3", "ffwd3w"):
            src = DP4A_DIR / "ffwd3_dp4a.comp"
        elif name == "attn":
            src = DP4A_DIR / "attn_dp4a.comp"
        elif name == "vitattn":
            src = DP4A_DIR / "vitattn_dp4a.comp"
        elif name.startswith("fswinp"):
            continue
        elif name.startswith("fswin") and "32" in name:
            src = DP4A_DIR / "fswin32_dp4a.comp"
            defs.append(kswap_def)
        elif name.startswith("fswin"):
            src = DP4A_DIR / "fswin_wide_dp4a.comp"
            defs.append(kswap_def)
        if src is not None:
            jobs.append((src, name, defs, tmp_spv / f"g_{name}.spv"))

    for gmode, suffix in [(1, "_grade"), (2, "_grade_accel")]:
        e = table["pipelines"]["fswinimagepost32"]
        defs = list(e["defines"]) + [kswap_def, f"NR_STYLE_GRADE={gmode}"]
        jobs.append((DP4A_DIR / "fswin32_dp4a.comp", f"fswinimagepost32{suffix}", defs, tmp_spv / f"g_fswinimagepost32{suffix}.spv"))

    print(f"Compiling {len(jobs)} Stage-2G 100%-DP4A shaders (incl. Style Grade)...", flush=True)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 6) as pool:
        for f in [pool.submit(comp, *j) for j in jobs]:
            f.result()
    print("ALL Stage-2G + Style Grade shaders compiled cleanly!", flush=True)

    print("\n=== Running test_pipelines_1m.exe on Stage-2G shaders ===", flush=True)
    r = subprocess.run([str(BUILD / "test_pipelines_1m.exe"), str(tmp_spv)], capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.stderr:
        print("STDERR:", r.stderr, flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)

    for p in tmp_spv.glob("g_*.spv"):
        shutil.copy2(p, sh_dir / p.name)

    out_dir = PORT / "outputs"
    in_1080 = WS / "ref-rdna3" / "docs" / "ngx-verification" / "310.8.0" / "single-frame-inputs" / "1920x1080.png"
    nv_1080 = WS / "ref-rdna3" / "docs" / "ngx-verification" / "310.9.16" / "single-frame-outputs" / "1920x1080_nvidia.png"
    r3_1080 = WS / "ref-rdna3" / "docs" / "ngx-verification" / "310.9.16" / "single-frame-outputs" / "1920x1080_dlssnr-amd-rdna3.png"
    w3_1080 = WS / "ref-rdna3" / "docs" / "ngx-verification" / "310.9.16" / "renodx-style-stack" / "input" / "witcher3_1920x1080.png"

    def run_res(label: str, png_in: Path, w: int, h: int, passes: int, per_layer: bool = False, ref_nv: Path | None = None, ref_r3: Path | None = None):
        img = Image.open(png_in).convert("RGBA")
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        in_raw = out_dir / f"{label}_in.rgba8"
        out_raw = out_dir / f"{label}_out.rgba8"
        in_raw.write_bytes(img.tobytes())
        env = os.environ.copy()
        env["NR_NO_PERSIST"] = "1"
        env["NR_TCHAIN"] = "0"
        if per_layer:
            env["NR_PER_LAYER"] = "1"
        else:
            env.pop("NR_PER_LAYER", None)
        cmd = [str(BUILD / "run_frame_rdna2.exe"), str(out_inst), str(in_raw), str(w), str(h), str(out_raw), str(passes)]
        print(f"\n=== Stage-2G {label} ({w}x{h}, {passes} passes) ===", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        print(r.stdout.strip(), flush=True)
        if r.stderr.strip():
            print("STDERR:", r.stderr.strip(), flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
        out_arr = np.frombuffer(out_raw.read_bytes(), np.uint8).reshape(h, w, 4)[..., :3]
        in_arr = np.array(img.convert("RGB"))
        out_png = out_dir / f"{label}_rx6700xt.png"
        Image.fromarray(out_arr).save(out_png)
        if ref_nv and ref_nv.exists():
            nv_arr = np.array(Image.open(ref_nv).convert("RGB"))
            d_rx = out_arr.astype(np.float64) - in_arr.astype(np.float64)
            d_nv = nv_arr.astype(np.float64) - in_arr.astype(np.float64)
            corr = float(np.corrcoef(d_rx.ravel(), d_nv.ravel())[0, 1])
            print(
                f">>> vs NVIDIA RTX 5090: PSNR = {psnr(out_arr, nv_arr):.2f} dB | Delta std = {d_rx.std():.2f} (NV {d_nv.std():.2f}) | Delta corr = {corr:.4f}",
                flush=True,
            )
        if ref_r3 and ref_r3.exists():
            r3_arr = np.array(Image.open(ref_r3).convert("RGB"))
            print(f">>> vs RX 7900 XTX (RDNA3): PSNR = {psnr(out_arr, r3_arr):.2f} dB", flush=True)

    run_res("verify_1080p_stage2g", in_1080, 1920, 1080, 7, per_layer=True, ref_nv=nv_1080, ref_r3=r3_1080)
    run_res("verify_900p_stage2g", in_1080, 1600, 900, 7, per_layer=False)
    run_res("verify_720p_stage2g", in_1080, 1280, 720, 10, per_layer=False)
    run_res("verify_540p_stage2g", in_1080, 960, 540, 12, per_layer=False)
    if w3_1080.exists():
        run_res("witcher3_1080p_stage2g", w3_1080, 1920, 1080, 5, per_layer=False)


if __name__ == "__main__":
    main()
