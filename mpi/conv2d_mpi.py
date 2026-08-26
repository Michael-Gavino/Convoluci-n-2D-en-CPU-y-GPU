"""
conv2d_mpi.py — Convolución 2D Paralela con MPI
=================================================
Proyecto 3: Convolución 2D en CPU y GPU
Computación Paralela y Distribuida

Estrategia de paralelización:
  1. Proceso 0 carga la imagen y la divide en franjas horizontales
  2. Scatterv distribuye cada franja a su proceso correspondiente
  3. Cada proceso intercambia "filas fantasma" (ghost rows) con sus vecinos
     para poder calcular la convolución correctamente en sus bordes
  4. Cada proceso aplica la convolución sobre su franja local
  5. Gatherv reúne todas las franjas procesadas en el proceso 0
  6. Proceso 0 guarda la imagen resultado

Uso:
    mpirun -np 4 python conv2d_mpi.py --input ../images/input/gray_gradient_512x512.png --kernel blur_3x3
    mpirun -np 2 python conv2d_mpi.py --input ../images/input/color_pattern_1024x1024.png --all-kernels
    mpirun -np 4 python conv2d_mpi.py --input ../images/input/gray_circles_512x512.png --kernel gaussian_5x5 --padding reflect
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from mpi4py import MPI
from PIL import Image
import os
import argparse

# ══════════════════════════════════════════════════════════════════
#  KERNELS (idénticos a la versión secuencial)
# ══════════════════════════════════════════════════════════════════

KERNELS = {
    "blur_3x3": (1.0 / 9.0) * np.ones((3, 3), dtype=np.float64),

    "sharpen_3x3": np.array([
        [ 0., -1.,  0.],
        [-1.,  5., -1.],
        [ 0., -1.,  0.],
    ], dtype=np.float64),

    "edge_detect_3x3": np.array([
        [-1., -1., -1.],
        [-1.,  8., -1.],
        [-1., -1., -1.],
    ], dtype=np.float64),

    "gaussian_5x5": (1.0 / 256.0) * np.array([
        [ 1.,  4.,  6.,  4.,  1.],
        [ 4., 16., 24., 16.,  4.],
        [ 6., 24., 36., 24.,  6.],
        [ 4., 16., 24., 16.,  4.],
        [ 1.,  4.,  6.,  4.,  1.],
    ], dtype=np.float64),
}


# ══════════════════════════════════════════════════════════════════
#  CONVOLUCIÓN LOCAL (se aplica en cada proceso)
# ══════════════════════════════════════════════════════════════════

def _conv_channel(channel: np.ndarray, kernel: np.ndarray,
                  pad: int, pad_mode: str) -> np.ndarray:
    """
    Convolución sobre un canal 2D.

    'channel' ya incluye las ghost rows arriba y abajo.
    Solo se aplica padding lateral (izquierda y derecha).

    Entrada : (pad + local_H + pad, W)
    Salida  : (local_H, W)
    """
    if pad_mode == "zero":
        padded = np.pad(channel, ((0, 0), (pad, pad)),
                        mode="constant", constant_values=0)
    else:
        padded = np.pad(channel, ((0, 0), (pad, pad)), mode="reflect")

    # sliding_window_view: cada posición tiene una ventana del tamaño del kernel
    windows = sliding_window_view(padded, kernel.shape)   # (local_H, W, kH, kW)
    return np.einsum("ijkl,kl->ij", windows, kernel)


# ══════════════════════════════════════════════════════════════════
#  PARTICIÓN EQUILIBRADA DE FILAS
# ══════════════════════════════════════════════════════════════════

def partition(H: int, n: int):
    """
    Divide H filas entre n procesos de forma equilibrada.
    Los primeros (H % n) procesos reciben una fila extra.

    Retorna
    -------
    counts : list[int]   filas asignadas a cada proceso
    displs : list[int]   fila inicial de cada proceso
    """
    base, extra = divmod(H, n)
    counts = [base + (1 if i < extra else 0) for i in range(n)]
    displs = [sum(counts[:i]) for i in range(n)]
    return counts, displs


# ══════════════════════════════════════════════════════════════════
#  INTERCAMBIO DE FILAS FANTASMA (ghost rows)
# ══════════════════════════════════════════════════════════════════

def exchange_ghost_rows(strip: np.ndarray, pad: int,
                        rank: int, n_procs: int,
                        comm: MPI.Comm, pad_mode: str) -> np.ndarray:
    """
    Intercambia 'pad' filas con los procesos vecinos usando Sendrecv.

    Sendrecv evita deadlocks porque parece send y receive como una
    operación atómica — el proceso no espera vaciar el buffer de envío
    antes de recibir.

    Convención de tags:
      tag=0 : datos que van hacia arriba   (proceso → proceso-1)
      tag=1 : datos que van hacia abajo    (proceso → proceso+1)

    Para procesos en el borde de la imagen (rank 0 y rank n-1),
    las ghost rows se rellenan con ceros (padding zero) o con el
    reflejo de las primeras/últimas filas (padding reflect).
    """
    local_H, W, C = strip.shape
    top_ghost = np.zeros((pad, W, C), dtype=np.float64)
    bot_ghost = np.zeros((pad, W, C), dtype=np.float64)

    # ── Intercambio con vecino superior (rank-1) ─────────────────
    if rank > 0:
        # Envío mis primeras 'pad' filas al proceso de arriba.
        # Recibo las últimas 'pad' filas del proceso de arriba.
        comm.Sendrecv(
            np.ascontiguousarray(strip[:pad]),
            dest=rank - 1, sendtag=0,
            recvbuf=top_ghost,
            source=rank - 1, recvtag=1,
        )
    elif pad_mode == "reflect":
        # Borde superior de la imagen: simular reflect
        for i in range(pad):
            src_row = min(i + 1, local_H - 1)
            top_ghost[pad - 1 - i] = strip[src_row]

    # ── Intercambio con vecino inferior (rank+1) ─────────────────
    if rank < n_procs - 1:
        # Envío mis últimas 'pad' filas al proceso de abajo.
        # Recibo las primeras 'pad' filas del proceso de abajo.
        comm.Sendrecv(
            np.ascontiguousarray(strip[-pad:]),
            dest=rank + 1, sendtag=1,
            recvbuf=bot_ghost,
            source=rank + 1, recvtag=0,
        )
    elif pad_mode == "reflect":
        # Borde inferior de la imagen: simular reflect
        for i in range(pad):
            src_row = max(local_H - 2 - i, 0)
            bot_ghost[i] = strip[src_row]

    # Apilar: [ghost_superior | franja local | ghost_inferior]
    return np.concatenate([top_ghost, strip, bot_ghost], axis=0)


# ══════════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL MPI
# ══════════════════════════════════════════════════════════════════

def run_mpi(input_path: str, kernel_name: str, pad_mode: str,
            output_dir: str):
    comm     = MPI.COMM_WORLD
    rank     = comm.Get_rank()
    n_procs  = comm.Get_size()
    kernel   = KERNELS[kernel_name]
    pad      = max(kernel.shape) // 2

    # ── Proceso 0: carga y prepara la imagen ─────────────────────
    image = None
    meta  = {}

    if rank == 0:
        img = Image.open(input_path)
        arr = np.array(img, dtype=np.float64)
        is_color = arr.ndim == 3
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]   # normalizar a (H, W, C=1)
        H, W, C = arr.shape
        image = np.ascontiguousarray(arr)
        meta  = {"H": H, "W": W, "C": C, "is_color": is_color}
        print(f"\n  [MPI np={n_procs}] {os.path.basename(input_path)}"
              f"  ({W}×{H} px)  kernel={kernel_name}")

    # ── Broadcast de metadatos a todos los procesos ───────────────
    meta     = comm.bcast(meta, root=0)
    H, W, C  = meta["H"], meta["W"], meta["C"]
    is_color = meta["is_color"]

    # ── Calcular partición de filas ───────────────────────────────
    row_counts, row_displs = partition(H, n_procs)
    local_H  = row_counts[rank]

    # Cantidad de elementos por proceso (aplanado: filas × cols × canales)
    elem_counts = [r * W * C for r in row_counts]
    elem_displs = [d * W * C for d in row_displs]

    # ── Scatter: distribuir franjas ───────────────────────────────
    local_buf = np.empty(local_H * W * C, dtype=np.float64)

    t_start = MPI.Wtime()   # iniciar cronómetro MPI

    comm.Scatterv(
        [image.ravel() if rank == 0 else None,
         elem_counts, elem_displs, MPI.DOUBLE],
        local_buf, root=0,
    )
    local_strip = local_buf.reshape(local_H, W, C)

    # ── Ghost rows: intercambiar bordes con vecinos ───────────────
    strip_gh = exchange_ghost_rows(
        local_strip, pad, rank, n_procs, comm, pad_mode
    )
    # strip_gh shape: (pad + local_H + pad, W, C)

    # ── Convolución local (un canal a la vez) ─────────────────────
    local_result = np.zeros((local_H, W, C), dtype=np.float64)
    for c in range(C):
        local_result[:, :, c] = _conv_channel(
            strip_gh[:, :, c], kernel, pad, pad_mode
        )

    # ── Gather: reunir resultados en proceso 0 ────────────────────
    result_flat = np.ascontiguousarray(local_result).ravel()
    full_flat   = np.empty(H * W * C, dtype=np.float64) if rank == 0 else None

    comm.Gatherv(
        result_flat,
        [full_flat, elem_counts, elem_displs, MPI.DOUBLE],
        root=0,
    )

    t_end   = MPI.Wtime()
    elapsed = t_end - t_start

    # ── Proceso 0: guardar imagen resultado ───────────────────────
    if rank == 0:
        result = full_flat.reshape(H, W, C)
        if not is_color:
            result = result[:, :, 0]   # quitar dimensión de canal en gris

        out_u8  = np.clip(result, 0, 255).astype(np.uint8)
        img_out = Image.fromarray(out_u8)
        if not is_color:
            img_out = img_out.convert("L")

        os.makedirs(output_dir, exist_ok=True)
        base     = os.path.splitext(os.path.basename(input_path))[0]
        out_path = os.path.join(output_dir,
                                f"{base}_{kernel_name}_mpi{n_procs}.png")
        img_out.save(out_path)

        print(f"    tiempo={elapsed:.4f} s  → {out_path}")
        return {
            "version": "mpi", "procs": n_procs,
            "image": os.path.basename(input_path),
            "size": f"{W}x{H}", "kernel": kernel_name,
            "time_s": round(elapsed, 6),
        }
    return None


# ══════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Convolución 2D MPI — Proyecto 3"
    )
    ap.add_argument("--input",       required=True)
    ap.add_argument("--kernel",      default="blur_3x3", choices=list(KERNELS))
    ap.add_argument("--padding",     default="zero", choices=["zero", "reflect"])
    ap.add_argument("--output",      default="../images/output")
    ap.add_argument("--all-kernels", action="store_true")
    args = ap.parse_args()

    kernels = list(KERNELS) if args.all_kernels else [args.kernel]
    for k in kernels:
        run_mpi(args.input, k, args.padding, args.output)
