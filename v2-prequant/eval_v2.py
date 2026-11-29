#!/usr/bin/env python3
"""Evaluate v2 Pre-Quantized INT8 vs optional v1 FP16-twin baseline on AMD RDNA 2 GPUs.

Computes exact PSNR, SSIM, MAE, and Delta Correlation against reference ground-truth PNGs
(e.g. NVIDIA RTX 5090 / AMD RX 7900 XTX) and saves full-res outputs + 50/50 split comparisons.

Usage:
  python v2-prequant/eval_v2.py --input <1080p.png> [--dist v2-prequant/dist] \\
      [--v1-dist <v1_dist_dir>] [--ref-nv <rtx5090.png>] [--ref-rdna3 <rdna3.png>] \\
      [--witcher3 <witcher3_1080p.png>] [--mode v2|both|full]
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parent


def psnr(a, b) -> float:
    import numpy as np
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.99 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def ssim(a, b) -> float:
    import numpy as np
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mx, my = x.mean(), y.mean()
    vx = ((x - mx) ** 2).mean()
    vy = ((y - my) ** 2).mean()
    vxy = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))


def run_case(
    bench_exe: Path,
    out_dir: Path,
    label: str,
    root: Path,
    png_in: Path,
    w: int,
    h: int,
    passes: int = 7,
    profile: bool = False,
    ref_nv: Path | None = None,
    ref_r3: Path | None = None,
):
    import numpy as np
    from PIL import Image
    img = Image.open(png_in).convert("RGBA")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    in_raw = out_dir / f"{label}_in.rgba8"
    out_raw = out_dir / f"{label}_out.rgba8"
    in_raw.write_bytes(img.tobytes())

    cmd = [str(bench_exe), str(root), str(in_raw), str(w), str(h), str(out_raw), str(passes)]
    if profile:
        cmd.append("--profile")
    print(f"\n==================== {label} ({w}x{h}, passes={passes}) ====================", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout.strip():
        print(r.stdout.strip(), flush=True)
    if r.stderr.strip():
        print("STDERR:", r.stderr.strip(), flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"bench_v2 failed on {label} (rc={r.returncode})")

    out_arr = np.frombuffer(out_raw.read_bytes(), np.uint8).reshape(h, w, 4)[..., :3]
    in_arr = np.array(img.convert("RGB"))
    out_png = out_dir / f"{label}.png"
    Image.fromarray(out_arr).save(out_png)
    print(
        f"Saved: {out_png} | mean_rgb={out_arr.mean(axis=(0, 1)).round(2).tolist()} "
        f"| in_vs_out_psnr={psnr(in_arr, out_arr):.2f} dB",
        flush=True,
    )

    if ref_nv and ref_nv.is_file():
        nv_arr = np.array(Image.open(ref_nv).convert("RGB"))
        d_rx = out_arr.astype(np.float64) - in_arr.astype(np.float64)
        d_nv = nv_arr.astype(np.float64) - in_arr.astype(np.float64)
        corr = float(np.corrcoef(d_rx.ravel(), d_nv.ravel())[0, 1])
        mae = float(np.mean(np.abs(out_arr.astype(np.float64) - nv_arr.astype(np.float64))))
        print(
            f">>> vs NVIDIA RTX 5090: PSNR = {psnr(out_arr, nv_arr):.2f} dB | SSIM = {ssim(out_arr, nv_arr):.5f} | "
            f"MAE = {mae:.3f}/255 | Delta std = {d_rx.std():.2f} (NV {d_nv.std():.2f}) | Delta corr = {corr:.4f}",
            flush=True,
        )
        if "v2" in label:
            split = nv_arr.copy()
            mid = w // 2
            split[:, mid:] = out_arr[:, mid:]
            split[:, mid - 1:mid + 1] = [255, 220, 0]
            split_png = out_dir / f"{label}_vs_rtx5090_split.png"
            Image.fromarray(split).save(split_png)
            print(f"Saved split comparison: {split_png}", flush=True)
    if ref_r3 and ref_r3.is_file():
        r3_arr = np.array(Image.open(ref_r3).convert("RGB"))
        print(f">>> vs RX 7900 XTX (RDNA3): PSNR = {psnr(out_arr, r3_arr):.2f} dB", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Benchmark & verify v2 Pre-Quantized INT8 DLSS 5 RDNA 2 engine.")
    ap.add_argument("--bench-exe", type=Path, default=V2 / "build" / "bench_v2.exe")
    ap.add_argument("--dist", type=Path, default=V2 / "dist", help="v2 dist root containing dlssnr-amd/shaders/")
    ap.add_argument("--v1-dist", type=Path, default=None, help="Optional v1 dist root for A/B comparison")
    ap.add_argument("--input", type=Path, required=True, help="1920x1080 input PNG frame")
    ap.add_argument("--ref-nv", type=Path, default=None, help="Optional RTX 5090 reference PNG for PSNR/SSIM")
    ap.add_argument("--ref-rdna3", type=Path, default=None, help="Optional RX 7900 XTX reference PNG")
    ap.add_argument("--witcher3", type=Path, default=None, help="Optional 1080p Witcher 3 input PNG")
    ap.add_argument("--out-dir", type=Path, default=V2 / "outputs")
    ap.add_argument("--mode", choices=("v1", "v2", "both", "full"), default="v2")
    args = ap.parse_args()
    try:
        import numpy  # noqa: F401
        import PIL    # noqa: F401
    except ImportError as exc:
        sys.exit(f"Missing dependency ({exc}). Install with: pip install numpy pillow")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("v1", "both", "full") and args.v1_dist:
        run_case(
            args.bench_exe, args.out_dir, "v1_baseline_1080p", args.v1_dist,
            args.input, 1920, 1080, passes=7, profile=True, ref_nv=args.ref_nv, ref_r3=args.ref_rdna3,
        )
    if args.mode in ("v2", "both", "full"):
        run_case(
            args.bench_exe, args.out_dir, "v2_int8_1080p", args.dist,
            args.input, 1920, 1080, passes=7, profile=True, ref_nv=args.ref_nv, ref_r3=args.ref_rdna3,
        )
    if args.mode == "full":
        run_case(args.bench_exe, args.out_dir, "v2_int8_900p", args.dist, args.input, 1600, 900, passes=7)
        run_case(args.bench_exe, args.out_dir, "v2_int8_720p", args.dist, args.input, 1280, 720, passes=10)
        if args.witcher3 and args.witcher3.is_file():
            run_case(args.bench_exe, args.out_dir, "v2_int8_witcher3_1080p", args.dist, args.witcher3, 1920, 1080, passes=5)


if __name__ == "__main__":
    main()
