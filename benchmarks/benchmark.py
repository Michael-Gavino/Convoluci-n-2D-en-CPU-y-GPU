#!/usr/bin/env python3
"""
benchmark.py — Benchmark completo del Proyecto 3
=================================================
Ejecuta las 3 versiones (secuencial, MPI, CUDA) con todos los kernels
y un subconjunto representativo de imágenes. Guarda los resultados en
'resultados.csv' para análisis e informe.

Uso:
    cd benchmarks
    python benchmark.py                    # benchmark estándar
    python benchmark.py --size 512         # solo imágenes de 512×512
    python benchmark.py --skip-cuda        # si no hay GPU disponible
"""

import subprocess
import sys
import os
import csv
import re
import time
import argparse
from pathlib import Path

# ──────────────────────────────────────────────────────────────────
#  RUTAS
# ──────────────────────────────────────────────────────────────────

ROOT    = Path(__file__).resolve().parent.parent
SEQ_PY  = ROOT / "sequential" / "conv2d_seq.py"
MPI_PY  = ROOT / "mpi"        / "conv2d_mpi.py"
CUDA_PY = ROOT / "cuda"       / "conv2d_cuda.py"
INPUT   = ROOT / "images"     / "input"
OUTPUT  = ROOT / "images"     / "output"
CSV_OUT = Path(__file__).resolve().parent / "resultados.csv"

# ──────────────────────────────────────────────────────────────────
#  CONFIGURACIÓN DEL BENCHMARK
# ──────────────────────────────────────────────────────────────────

KERNELS   = ["blur_3x3", "sharpen_3x3", "edge_detect_3x3", "gaussian_5x5"]
MPI_PROCS = [1, 2, 4]

# Imágenes representativas (una gris y una color por tamaño)
BASE_IMAGES = [
    ("gray_gradient_{s}x{s}.png",  "gris"),
    ("color_pattern_{s}x{s}.png",  "color"),
]
SIZES = [256, 512, 1024]      # 2048 puede tardar mucho en secuencial


# ──────────────────────────────────────────────────────────────────
#  EJECUCIÓN DE SUBPROCESOS
# ──────────────────────────────────────────────────────────────────

def run_cmd(cmd: list, timeout: int = 600) -> tuple[str, int]:
    """Ejecuta un comando y devuelve (salida_combinada, código_retorno)."""
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        return r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return "TIMEOUT", 1
    except Exception as e:
        return str(e), 1


# ──────────────────────────────────────────────────────────────────
#  PARSEO DE TIEMPOS
# ──────────────────────────────────────────────────────────────────

def parse_seq(output: str) -> float | None:
    """Extrae tiempo de la salida secuencial: '  [numpy] blur_3x3  0.1234 s'"""
    m = re.search(r"(\d+\.\d+)\s+s", output)
    return float(m.group(1)) if m else None

def parse_mpi(output: str) -> float | None:
    """Extrae tiempo MPI: 'tiempo=0.1234 s'"""
    m = re.search(r"tiempo=(\d+\.\d+)", output)
    return float(m.group(1)) if m else None

def parse_cuda(output: str) -> tuple[float | None, float | None]:
    """Extrae tiempo total y solo GPU: 'total=0.1234s ... GPU=0.0056s'"""
    m_total = re.search(r"total=(\d+\.\d+)", output)
    m_gpu   = re.search(r"GPU=(\d+\.\d+)", output)
    t_total = float(m_total.group(1)) if m_total else None
    t_gpu   = float(m_gpu.group(1))   if m_gpu   else None
    return t_total, t_gpu


# ──────────────────────────────────────────────────────────────────
#  BENCHMARK PRINCIPAL
# ──────────────────────────────────────────────────────────────────

def run_benchmark(sizes: list[int], skip_cuda: bool) -> list[dict]:
    rows   = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    # Construir lista de imágenes a procesar
    images = []
    for size in sizes:
        for tmpl, img_mode in BASE_IMAGES:
            name = tmpl.format(s=size)
            path = INPUT / name
            if path.exists():
                images.append((path, name, size, img_mode))

    print(f"\n{'═'*70}")
    print(f"  BENCHMARK — Convolución 2D")
    print(f"  Imágenes: {len(images)}  |  Kernels: {len(KERNELS)}  |  MPI procs: {MPI_PROCS}")
    print(f"{'═'*70}")

    for img_path, img_name, size, img_mode in images:
        print(f"\n{'─'*70}")
        print(f"  Imagen: {img_name}  ({size}×{size} px, {img_mode})")
        print(f"{'─'*70}")

        for kernel in KERNELS:
            print(f"\n  Kernel: {kernel}")

            # ── Secuencial ───────────────────────────────────────
            cmd = [python, str(SEQ_PY),
                   "--input", str(img_path), "--kernel", kernel,
                   "--output", str(OUTPUT)]
            out, rc = run_cmd(cmd)
            t_seq = parse_seq(out)
            if t_seq is not None:
                print(f"    [SEQ]       {t_seq:.4f} s")
                rows.append({"version": "secuencial", "procs": 1,
                             "image": img_name, "size": size,
                             "mode": img_mode, "kernel": kernel,
                             "time_s": round(t_seq, 6),
                             "speedup": 1.0, "eficiencia": 1.0})
            else:
                print(f"    [SEQ]       ERROR → {out[:80]}")

            # ── MPI ──────────────────────────────────────────────
            for np in MPI_PROCS:
                cmd = ["mpirun", "--oversubscribe", "-np", str(np),
                       python, str(MPI_PY),
                       "--input", str(img_path), "--kernel", kernel,
                       "--output", str(OUTPUT)]
                out, rc = run_cmd(cmd)
                t_mpi = parse_mpi(out)
                if t_mpi is not None:
                    speedup    = round(t_seq / t_mpi, 4)   if t_seq else None
                    eficiencia = round(speedup / np, 4)     if speedup else None
                    print(f"    [MPI np={np}]   {t_mpi:.4f} s"
                          f"  speedup={speedup}  efic={eficiencia}")
                    rows.append({"version": "mpi", "procs": np,
                                 "image": img_name, "size": size,
                                 "mode": img_mode, "kernel": kernel,
                                 "time_s": round(t_mpi, 6),
                                 "speedup": speedup,
                                 "eficiencia": eficiencia})
                else:
                    print(f"    [MPI np={np}]   ERROR")

            # ── CUDA ─────────────────────────────────────────────
            if not skip_cuda:
                cmd = [python, str(CUDA_PY),
                       "--input", str(img_path), "--kernel", kernel,
                       "--output", str(OUTPUT)]
                out, rc = run_cmd(cmd)
                t_total, t_gpu = parse_cuda(out)
                if t_total is not None:
                    speedup = round(t_seq / t_total, 4) if t_seq else None
                    print(f"    [CUDA]      {t_total:.4f} s"
                          f"  (GPU puro={t_gpu:.4f} s)"
                          f"  speedup={speedup}")
                    rows.append({"version": "cuda", "procs": 1,
                                 "image": img_name, "size": size,
                                 "mode": img_mode, "kernel": kernel,
                                 "time_s": round(t_total, 6),
                                 "t_gpu_s": round(t_gpu, 6) if t_gpu else None,
                                 "speedup": speedup,
                                 "eficiencia": None})
                else:
                    print(f"    [CUDA]      N/A (sin GPU o error)")
            else:
                print(f"    [CUDA]      omitido (--skip-cuda)")

    return rows


# ──────────────────────────────────────────────────────────────────
#  GUARDAR CSV
# ──────────────────────────────────────────────────────────────────

def save_csv(rows: list[dict]) -> None:
    fieldnames = ["version", "procs", "image", "size", "mode",
                  "kernel", "time_s", "t_gpu_s", "speedup", "eficiencia"]
    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\n  CSV guardado: {CSV_OUT}  ({len(rows)} filas)")


# ──────────────────────────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark Proyecto 3")
    ap.add_argument("--size",      type=int, nargs="+", default=SIZES,
                    choices=[256, 512, 1024, 2048],
                    help="Tamaños de imagen a evaluar")
    ap.add_argument("--skip-cuda", action="store_true",
                    help="Omitir versión CUDA (si no hay GPU)")
    args = ap.parse_args()

    t0   = time.perf_counter()
    rows = run_benchmark(args.size, args.skip_cuda)
    save_csv(rows)

    print(f"\n  Tiempo total benchmark: {time.perf_counter()-t0:.1f} s")
    print(f"  Ejecuta 'python plot_results.py' para generar los gráficos")
