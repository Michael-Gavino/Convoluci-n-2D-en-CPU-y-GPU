#!/usr/bin/env python3
"""
plot_results.py — Generador de gráficos de rendimiento
=======================================================
Lee 'resultados.csv' y genera los gráficos para el informe técnico:
  1. Tiempos de ejecución por versión y kernel (imagen 512×512)
  2. Speedup MPI vs número de procesos
  3. Eficiencia MPI por kernel
  4. Escalabilidad: tiempo vs tamaño de imagen
  5. Comparativa CUDA: tiempo total vs tiempo GPU puro

Uso:
    cd benchmarks
    python plot_results.py
    python plot_results.py --size 1024       # gráfico 1 con tamaño distinto
    python plot_results.py --output ./plots  # carpeta de salida personalizada
"""

import csv
import os
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ──────────────────────────────────────────────────────────────────
#  CONFIGURACIÓN DE ESTILO
# ──────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.dpi":       150,
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "legend.fontsize":  10,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

COLORS = {
    "secuencial": "#4C72B0",
    "mpi_1":      "#55A868",
    "mpi_2":      "#C44E52",
    "mpi_4":      "#DD8452",
    "cuda":       "#8172B2",
}

KERNEL_LABELS = {
    "blur_3x3":       "Blur 3×3",
    "sharpen_3x3":    "Sharpen 3×3",
    "edge_detect_3x3":"Edge Detect 3×3",
    "gaussian_5x5":   "Gaussian 5×5",
}

KERNELS = list(KERNEL_LABELS.keys())

CSV_PATH    = Path(__file__).resolve().parent / "resultados.csv"
OUTPUT_DIR  = Path(__file__).resolve().parent / "plots"


# ──────────────────────────────────────────────────────────────────
#  LECTURA DEL CSV
# ──────────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró '{path}'.\n"
            "Ejecuta primero: python benchmark.py"
        )
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row["size"]      = int(row["size"])  if row["size"]      else None
            row["procs"]     = int(row["procs"]) if row["procs"]     else None
            row["time_s"]    = float(row["time_s"])    if row["time_s"]    else None
            row["speedup"]   = float(row["speedup"])   if row["speedup"]   else None
            row["eficiencia"]= float(row["eficiencia"])if row["eficiencia"] else None
            row["t_gpu_s"]   = float(row["t_gpu_s"])   if row.get("t_gpu_s") else None
            rows.append(row)
    return rows


def get(rows, version=None, procs=None, size=None, kernel=None, mode=None):
    """Filtro de filas."""
    out = rows
    if version is not None: out = [r for r in out if r["version"] == version]
    if procs   is not None: out = [r for r in out if r["procs"]   == procs]
    if size    is not None: out = [r for r in out if r["size"]    == size]
    if kernel  is not None: out = [r for r in out if r["kernel"]  == kernel]
    if mode    is not None: out = [r for r in out if r["mode"]    == mode]
    return out


# ──────────────────────────────────────────────────────────────────
#  GRÁFICO 1 — Tiempos por versión y kernel (tamaño fijo)
# ──────────────────────────────────────────────────────────────────

def plot_times_by_kernel(rows, size=512, mode="gris", out_dir=OUTPUT_DIR):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(KERNELS))
    width = 0.18
    labels_k = [KERNEL_LABELS[k] for k in KERNELS]

    versions = [
        ("secuencial", 1,  "Secuencial",  COLORS["secuencial"]),
        ("mpi",        2,  "MPI (2 proc)",COLORS["mpi_2"]),
        ("mpi",        4,  "MPI (4 proc)",COLORS["mpi_4"]),
        ("cuda",       1,  "CUDA",        COLORS["cuda"]),
    ]

    for i, (ver, procs, label, color) in enumerate(versions):
        times = []
        for k in KERNELS:
            rs = get(rows, version=ver, procs=procs, size=size, kernel=k, mode=mode)
            times.append(rs[0]["time_s"] if rs else 0)
        ax.bar(x + i * width, times, width, label=label, color=color, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels_k)
    ax.set_ylabel("Tiempo (s)")
    ax.set_title(f"Tiempos de ejecución por versión — {size}×{size} px ({mode})")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    path = out_dir / f"01_tiempos_kernel_{size}_{mode}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────────────────────────
#  GRÁFICO 2 — Speedup MPI vs número de procesos
# ──────────────────────────────────────────────────────────────────

def plot_speedup_mpi(rows, size=512, mode="gris", out_dir=OUTPUT_DIR):
    fig, ax = plt.subplots(figsize=(8, 5))
    procs_list = [1, 2, 4]

    for k in KERNELS:
        speedups = []
        for nproc in procs_list:
            rs = get(rows, version="mpi", procs=nproc, size=size, kernel=k, mode=mode)
            speedups.append(rs[0]["speedup"] if rs else None)
        valid = [(p, s) for p, s in zip(procs_list, speedups) if s is not None]
        if valid:
            px, sy = zip(*valid)
            ax.plot(px, sy, marker="o", label=KERNEL_LABELS[k])

    # Línea de speedup ideal
    ax.plot(procs_list, procs_list, "k--", alpha=0.4, label="Ideal")
    ax.set_xticks(procs_list)
    ax.set_xlabel("Número de procesos MPI")
    ax.set_ylabel("Speedup  (T_seq / T_mpi)")
    ax.set_title(f"Speedup MPI — {size}×{size} px ({mode})")
    ax.legend()

    path = out_dir / f"02_speedup_mpi_{size}_{mode}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────────────────────────
#  GRÁFICO 3 — Eficiencia MPI por kernel
# ──────────────────────────────────────────────────────────────────

def plot_efficiency_mpi(rows, size=512, mode="gris", out_dir=OUTPUT_DIR):
    fig, ax = plt.subplots(figsize=(8, 5))
    procs_list = [1, 2, 4]
    x = np.arange(len(KERNELS))
    width = 0.28

    for i, nproc in enumerate([2, 4]):
        efics = []
        for k in KERNELS:
            rs = get(rows, version="mpi", procs=nproc, size=size, kernel=k, mode=mode)
            efics.append(rs[0]["eficiencia"] if rs else 0)
        ax.bar(x + i * width, efics, width,
               label=f"MPI {nproc} proc",
               color=COLORS[f"mpi_{nproc}"], alpha=0.85)

    ax.axhline(1.0, color="k", linestyle="--", alpha=0.4, label="Eficiencia ideal")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([KERNEL_LABELS[k] for k in KERNELS])
    ax.set_ylabel("Eficiencia  (Speedup / nprocs)")
    ax.set_title(f"Eficiencia MPI — {size}×{size} px ({mode})")
    ax.set_ylim(0, 1.3)
    ax.legend()

    path = out_dir / f"03_eficiencia_mpi_{size}_{mode}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────────────────────────
#  GRÁFICO 4 — Escalabilidad: tiempo vs tamaño de imagen
# ──────────────────────────────────────────────────────────────────

def plot_scaling(rows, kernel="blur_3x3", mode="gris", out_dir=OUTPUT_DIR):
    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = sorted({r["size"] for r in rows if r["size"] is not None})

    versions = [
        ("secuencial", 1, "Secuencial", COLORS["secuencial"]),
        ("mpi",        4, "MPI 4 proc", COLORS["mpi_4"]),
        ("cuda",       1, "CUDA",       COLORS["cuda"]),
    ]
    for ver, procs, label, color in versions:
        times = []
        valid_sizes = []
        for sz in sizes:
            rs = get(rows, version=ver, procs=procs, size=sz,
                     kernel=kernel, mode=mode)
            if rs and rs[0]["time_s"]:
                times.append(rs[0]["time_s"])
                valid_sizes.append(sz)
        if times:
            ax.plot(valid_sizes, times, marker="o", label=label, color=color)

    ax.set_xlabel("Tamaño de imagen (px)")
    ax.set_ylabel("Tiempo (s)")
    ax.set_title(f"Escalabilidad vs tamaño de imagen — kernel: {KERNEL_LABELS[kernel]} ({mode})")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}×{s}" for s in sizes])
    ax.legend()

    path = out_dir / f"04_escalabilidad_{kernel}_{mode}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────────────────────────
#  GRÁFICO 5 — CUDA: transferencia vs cómputo
# ──────────────────────────────────────────────────────────────────

def plot_cuda_breakdown(rows, size=512, mode="gris", out_dir=OUTPUT_DIR):
    cuda_rows = get(rows, version="cuda", size=size, mode=mode)
    if not cuda_rows:
        print("  ⚠  Sin datos CUDA para el gráfico 5")
        return

    kernels_found = [k for k in KERNELS
                     if any(r["kernel"] == k for r in cuda_rows)]
    if not kernels_found:
        return

    labels   = [KERNEL_LABELS[k] for k in kernels_found]
    t_gpu    = []
    t_transf = []

    for k in kernels_found:
        rs = get(cuda_rows, kernel=k)
        if rs:
            r = rs[0]
            tg = r.get("t_gpu_s") or 0
            tt = (r["time_s"] or 0) - tg
            t_gpu.append(tg)
            t_transf.append(max(tt, 0))

    x = np.arange(len(kernels_found))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, t_gpu,    label="Cómputo GPU",       color=COLORS["cuda"],   alpha=0.85)
    ax.bar(x, t_transf, bottom=t_gpu,
           label="Transferencia CPU↔GPU", color="#B8A9D0", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tiempo (s)")
    ax.set_title(f"CUDA: cómputo vs transferencia — {size}×{size} px ({mode})")
    ax.legend()

    path = out_dir / f"05_cuda_breakdown_{size}_{mode}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gráficos de rendimiento — Proyecto 3")
    ap.add_argument("--size",   type=int, default=512,
                    help="Tamaño de imagen para gráficos 1-3 y 5 (default: 512)")
    ap.add_argument("--mode",   default="gris", choices=["gris", "color"],
                    help="Tipo de imagen (default: gris)")
    ap.add_argument("--output", type=Path, default=OUTPUT_DIR,
                    help="Directorio de salida de los gráficos")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"\n  Leyendo: {CSV_PATH}")
    rows = load_csv(CSV_PATH)
    print(f"  {len(rows)} filas cargadas")
    print(f"\n  Generando gráficos en: {args.output}/")

    plot_times_by_kernel(rows, size=args.size, mode=args.mode, out_dir=args.output)
    plot_speedup_mpi    (rows, size=args.size, mode=args.mode, out_dir=args.output)
    plot_efficiency_mpi (rows, size=args.size, mode=args.mode, out_dir=args.output)
    plot_scaling        (rows, kernel="blur_3x3", mode=args.mode, out_dir=args.output)
    plot_cuda_breakdown (rows, size=args.size, mode=args.mode, out_dir=args.output)

    print(f"\n  5 gráficos guardados en: {args.output}/")
