"""
conv2d_seq.py — Convolución 2D Secuencial
==========================================
Proyecto 3: Convolución 2D en CPU y GPU
Computación Paralela y Distribuida

Implementa la convolución 2D completa en CPU de forma secuencial.
Incluye dos variantes para comparar internamente:
  - Bucles Python  : explícita, lenta, didáctica (flag --loops)
  - NumPy          : usando sliding_window_view + einsum (default)

Uso:
    python conv2d_seq.py --input ../images/input/gray_gradient_512x512.png --kernel blur_3x3
    python conv2d_seq.py --input ../images/input/color_pattern_1024x1024.png --all-kernels
    python conv2d_seq.py --input ../images/input/gray_circles_256x256.png --kernel edge_detect_3x3 --loops
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
import time
import os
import argparse

# ══════════════════════════════════════════════════════════════════
#  KERNELS DE CONVOLUCIÓN
# ══════════════════════════════════════════════════════════════════

KERNELS = {
    # Media aritmética de la vecindad 3×3 — suaviza la imagen
    "blur_3x3": (1.0 / 9.0) * np.ones((3, 3), dtype=np.float64),

    # Amplifica el píxel central y resta vecinos — aumenta nitidez
    "sharpen_3x3": np.array([
        [ 0., -1.,  0.],
        [-1.,  5., -1.],
        [ 0., -1.,  0.],
    ], dtype=np.float64),

    # Suma cero con énfasis en el centro — resalta bordes y transiciones
    "edge_detect_3x3": np.array([
        [-1., -1., -1.],
        [-1.,  8., -1.],
        [-1., -1., -1.],
    ], dtype=np.float64),

    # Distribución gaussiana discreta 5×5 — suavizado de alta calidad
    "gaussian_5x5": (1.0 / 256.0) * np.array([
        [ 1.,  4.,  6.,  4.,  1.],
        [ 4., 16., 24., 16.,  4.],
        [ 6., 24., 36., 24.,  6.],
        [ 4., 16., 24., 16.,  4.],
        [ 1.,  4.,  6.,  4.,  1.],
    ], dtype=np.float64),
}


# ══════════════════════════════════════════════════════════════════
#  PADDING
# ══════════════════════════════════════════════════════════════════

def apply_padding(image: np.ndarray, pad: int, mode: str = "zero") -> np.ndarray:
    """
    Aplica padding alrededor de la imagen para mantener dimensiones de salida.

    Parámetros
    ----------
    image : ndarray  shape (H, W) o (H, W, C)
    pad   : int      píxeles a añadir en cada borde
    mode  : str      'zero'    → rellena con ceros
                     'reflect' → reflejo especular (no repite el borde)

    Retorna
    -------
    ndarray con 2*pad extra en cada dimensión espacial
    """
    if image.ndim == 2:
        pw = ((pad, pad), (pad, pad))
    else:
        pw = ((pad, pad), (pad, pad), (0, 0))      # no padear canales

    if mode == "zero":
        return np.pad(image, pw, mode="constant", constant_values=0)
    elif mode == "reflect":
        return np.pad(image, pw, mode="reflect")
    else:
        raise ValueError(f"Padding desconocido: '{mode}'. Use 'zero' o 'reflect'.")


# ══════════════════════════════════════════════════════════════════
#  VARIANTE A — BUCLES ANIDADOS (didáctica, lenta)
# ══════════════════════════════════════════════════════════════════

def _conv_channel_loops(padded: np.ndarray,
                        kernel: np.ndarray, pad: int) -> np.ndarray:
    """
    Convolución 2D sobre un canal usando bucles Python explícitos.

    Ecuación:
        output[i, j] = Σ_m Σ_n  padded[i+m, j+n] · kernel[m, n]

    Complejidad: O(H · W · kH · kW) en Python puro → lento en imágenes grandes.
    Útil para entender el algoritmo antes de optimizarlo.
    """
    kH, kW = kernel.shape
    H_out = padded.shape[0] - 2 * pad
    W_out = padded.shape[1] - 2 * pad
    output = np.zeros((H_out, W_out), dtype=np.float64)

    for i in range(H_out):
        for j in range(W_out):
            # Región de tamaño (kH, kW) centrada en el píxel (i, j)
            region = padded[i : i + kH, j : j + kW]
            output[i, j] = np.sum(region * kernel)

    return output


def convolve2d_loops(image: np.ndarray, kernel: np.ndarray,
                     pad_mode: str = "zero") -> np.ndarray:
    """Convolución completa (gris o RGB) con bucles Python."""
    pad = max(kernel.shape) // 2
    img_f = image.astype(np.float64)

    if img_f.ndim == 2:
        return _conv_channel_loops(apply_padding(img_f, pad, pad_mode), kernel, pad)

    return np.stack([
        _conv_channel_loops(apply_padding(img_f[:, :, c], pad, pad_mode), kernel, pad)
        for c in range(img_f.shape[2])
    ], axis=2)


# ══════════════════════════════════════════════════════════════════
#  VARIANTE B — NUMPY OPTIMIZADO (para benchmarks)
# ══════════════════════════════════════════════════════════════════

def _conv_channel_numpy(channel: np.ndarray, kernel: np.ndarray,
                        pad: int, pad_mode: str) -> np.ndarray:
    """
    Convolución usando sliding_window_view — sin bucles Python.

    sliding_window_view crea una vista (H, W, kH, kW) que representa
    todas las ventanas de tamaño kernel a la vez. La suma ponderada
    se calcula con einsum en una sola operación vectorizada en C.

    Mismo resultado que la versión con bucles, mucho más rápida.
    """
    padded = apply_padding(channel, pad, pad_mode)
    windows = sliding_window_view(padded, kernel.shape)     # (H, W, kH, kW)
    return np.einsum("ijkl,kl->ij", windows, kernel)


def convolve2d_numpy(image: np.ndarray, kernel: np.ndarray,
                     pad_mode: str = "zero") -> np.ndarray:
    """Convolución completa (gris o RGB) con NumPy optimizado."""
    pad = max(kernel.shape) // 2
    img_f = image.astype(np.float64)

    if img_f.ndim == 2:
        return _conv_channel_numpy(img_f, kernel, pad, pad_mode)

    return np.stack([
        _conv_channel_numpy(img_f[:, :, c], kernel, pad, pad_mode)
        for c in range(img_f.shape[2])
    ], axis=2)


# ══════════════════════════════════════════════════════════════════
#  UTILIDADES
# ══════════════════════════════════════════════════════════════════

def save_result(array: np.ndarray, path: str, is_gray: bool) -> None:
    """Recorta a [0,255], convierte a uint8 y guarda como PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr_u8 = np.clip(array, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr_u8)
    if is_gray:
        img = img.convert("L")
    img.save(path)
    print(f"    → {path}")


# ══════════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════

def run(input_path: str, kernel_name: str, pad_mode: str,
        output_dir: str, use_loops: bool = False) -> dict:
    """
    Carga imagen, aplica convolución secuencial y guarda resultado.

    Retorna dict con metadatos y tiempo de ejecución (para benchmark).
    """
    img = Image.open(input_path)
    image = np.array(img)
    is_gray = image.ndim == 2
    H, W = image.shape[:2]
    mode = "gris" if is_gray else "color"
    impl = "loops" if use_loops else "numpy"
    kernel = KERNELS[kernel_name]

    print(f"  [{impl:5s}] {kernel_name:22s}", end="  ", flush=True)

    t0 = time.perf_counter()
    result = convolve2d_loops(image, kernel, pad_mode) if use_loops \
             else convolve2d_numpy(image, kernel, pad_mode)
    elapsed = time.perf_counter() - t0

    print(f"{elapsed:.4f} s")

    base = os.path.splitext(os.path.basename(input_path))[0]
    out = os.path.join(output_dir, f"{base}_{kernel_name}_{impl}_seq.png")
    save_result(result, out, is_gray)

    return {
        "version": "secuencial", "impl": impl,
        "image": os.path.basename(input_path),
        "size": f"{W}x{H}", "mode": mode,
        "kernel": kernel_name, "time_s": round(elapsed, 6),
    }


# ══════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Convolución 2D Secuencial — Proyecto 3"
    )
    ap.add_argument("--input",       required=True,
                    help="Ruta a la imagen (.png o .jpg)")
    ap.add_argument("--kernel",      default="blur_3x3", choices=list(KERNELS),
                    help="Kernel a aplicar")
    ap.add_argument("--padding",     default="zero", choices=["zero", "reflect"],
                    help="Modo de padding en los bordes")
    ap.add_argument("--output",      default="../images/output",
                    help="Directorio de salida")
    ap.add_argument("--all-kernels", action="store_true",
                    help="Aplica los 4 kernels a la misma imagen")
    ap.add_argument("--loops",       action="store_true",
                    help="Usar bucles Python en lugar de NumPy (más lento)")
    args = ap.parse_args()

    img_arr = np.array(Image.open(args.input))
    H, W = img_arr.shape[:2]
    print(f"\n{'═'*60}")
    print(f"  Secuencial — {os.path.basename(args.input)}  ({W}×{H} px)")
    print(f"{'═'*60}")

    kernels = list(KERNELS) if args.all_kernels else [args.kernel]
    results = [run(args.input, k, args.padding, args.output, args.loops)
               for k in kernels]

    if len(results) > 1:
        print(f"\n  Total: {sum(r['time_s'] for r in results):.4f} s")
