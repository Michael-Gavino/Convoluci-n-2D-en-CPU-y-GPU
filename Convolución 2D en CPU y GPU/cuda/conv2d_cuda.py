"""
conv2d_cuda.py — Convolución 2D en GPU con CuPy
================================================
Proyecto 3: Convolución 2D en CPU y GPU
Computación Paralela y Distribuida

Implementa convolución 2D en GPU usando dos variantes:
  - cupy.ndimage.convolve : API de alto nivel, simple y eficiente (default)
  - RawKernel CUDA        : kernel C personalizado, máximo control sobre GPU

El tiempo medido INCLUYE transferencia CPU→GPU→CPU para comparación
justa con las versiones CPU. Los tiempos se reportan por separado
para analizar el costo de transferencia vs cómputo GPU.

Uso:
    python conv2d_cuda.py --input ../images/input/gray_gradient_512x512.png --kernel blur_3x3
    python conv2d_cuda.py --input ../images/input/color_pattern_1024x1024.png --all-kernels
    python conv2d_cuda.py --input ../images/input/gray_circles_512x512.png --kernel gaussian_5x5 --raw
"""

import numpy as np
import cupy as cp
import cupyx.scipy.ndimage as cpnd
from PIL import Image
import time
import os
import argparse

# ══════════════════════════════════════════════════════════════════
#  KERNELS (float32 para GPU — más eficiente que float64 en CUDA)
# ══════════════════════════════════════════════════════════════════

KERNELS = {
    "blur_3x3": (1.0 / 9.0) * np.ones((3, 3), dtype=np.float32),

    "sharpen_3x3": np.array([
        [ 0., -1.,  0.],
        [-1.,  5., -1.],
        [ 0., -1.,  0.],
    ], dtype=np.float32),

    "edge_detect_3x3": np.array([
        [-1., -1., -1.],
        [-1.,  8., -1.],
        [-1., -1., -1.],
    ], dtype=np.float32),

    "gaussian_5x5": (1.0 / 256.0) * np.array([
        [ 1.,  4.,  6.,  4.,  1.],
        [ 4., 16., 24., 16.,  4.],
        [ 6., 24., 36., 24.,  6.],
        [ 4., 16., 24., 16.,  4.],
        [ 1.,  4.,  6.,  4.,  1.],
    ], dtype=np.float32),
}


# ══════════════════════════════════════════════════════════════════
#  KERNEL CUDA PERSONALIZADO (RawKernel)
#
#  Cada hilo CUDA calcula exactamente UN píxel de salida.
#  El grid de hilos tiene dimensiones (W/16, H/16) bloques de 16×16.
#
#  La imagen de entrada YA tiene padding aplicado en GPU.
#  Cada hilo lee la ventana del kernel centrada en su píxel.
# ══════════════════════════════════════════════════════════════════

_CUDA_SOURCE = r"""
extern "C" __global__
void conv2d_raw(
    const float* __restrict__ input,   // imagen con padding: (H+2p) x (W+2p)
    const float* __restrict__ kernel,  // kernel aplanado: kH*kW elementos
    float*       __restrict__ output,  // imagen salida: H x W
    const int H,    // alto de salida (sin padding)
    const int W,    // ancho de salida (sin padding)
    const int kH,   // alto del kernel
    const int kW,   // ancho del kernel
    const int pad   // tamaño del padding
) {
    // Coordenadas del píxel de salida que calcula este hilo
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Guardia: ignorar hilos fuera de los límites de la imagen
    if (row >= H || col >= W) return;

    const int W_pad = W + 2 * pad;   // ancho de la imagen con padding
    float acc = 0.0f;

    // Recorrer todos los elementos del kernel
    for (int m = 0; m < kH; m++) {
        for (int n = 0; n < kW; n++) {
            // En la imagen con padding, el píxel (row,col) corresponde
            // a (row+m, col+n) — el padding ya está incorporado
            acc += input[(row + m) * W_pad + (col + n)]
                 * kernel[m * kW + n];
        }
    }

    output[row * W + col] = acc;
}
"""

# Compilar el kernel CUDA una sola vez al importar el módulo
_raw_kernel = cp.RawKernel(_CUDA_SOURCE, "conv2d_raw")


# ══════════════════════════════════════════════════════════════════
#  CONVOLUCIÓN CON RAWKERNEL (variante avanzada)
# ══════════════════════════════════════════════════════════════════

def _conv_channel_raw(channel_gpu: cp.ndarray,
                      kernel_gpu: cp.ndarray,
                      pad: int, pad_mode: str) -> cp.ndarray:
    """
    Convolución de un canal 2D usando el RawKernel CUDA.

    Pasos:
      1. Aplica padding en GPU (cp.pad)
      2. Lanza el kernel con grilla de bloques 16×16
      3. Sincroniza el stream para asegurar completitud

    Parámetros
    ----------
    channel_gpu : cp.ndarray (H, W) en GPU, float32
    kernel_gpu  : cp.ndarray (kH, kW) en GPU, float32
    pad         : int
    pad_mode    : 'zero' | 'reflect'

    Retorna
    -------
    cp.ndarray (H, W) en GPU
    """
    H, W = channel_gpu.shape
    kH, kW = kernel_gpu.shape

    # Padding en GPU
    if pad_mode == "zero":
        padded = cp.pad(channel_gpu, pad, mode="constant", constant_values=0)
    else:
        padded = cp.pad(channel_gpu, pad, mode="reflect")

    # Asegurar arrays contiguos en memoria (necesario para el kernel)
    padded      = cp.ascontiguousarray(padded.astype(cp.float32))
    kernel_flat = cp.ascontiguousarray(kernel_gpu.ravel().astype(cp.float32))
    output_gpu  = cp.empty((H, W), dtype=cp.float32)

    # Configuración de la grilla: bloques de 16×16 hilos
    BLOCK = (16, 16, 1)
    grid  = ((W + 15) // 16, (H + 15) // 16, 1)

    _raw_kernel(
        grid, BLOCK,
        (padded, kernel_flat, output_gpu,
         np.int32(H), np.int32(W),
         np.int32(kH), np.int32(kW),
         np.int32(pad))
    )
    cp.cuda.Stream.null.synchronize()
    return output_gpu


# ══════════════════════════════════════════════════════════════════
#  CONVOLUCIÓN CON cupy.ndimage (variante simple)
# ══════════════════════════════════════════════════════════════════

def _conv_channel_ndimage(channel_gpu: cp.ndarray,
                          kernel_gpu: cp.ndarray,
                          pad_mode: str) -> cp.ndarray:
    """
    Convolución usando cupyx.scipy.ndimage.convolve.
    API de alto nivel — maneja padding y optimizaciones internamente.
    """
    mode = "constant" if pad_mode == "zero" else "reflect"
    return cpnd.convolve(channel_gpu, kernel_gpu,
                         mode=mode, cval=0.0)


# ══════════════════════════════════════════════════════════════════
#  CONVOLUCIÓN COMPLETA EN GPU (gris o color)
# ══════════════════════════════════════════════════════════════════

def convolve2d_gpu(image: np.ndarray, kernel: np.ndarray,
                   pad_mode: str = "zero",
                   use_raw: bool = False) -> tuple:
    """
    Convolución 2D completa en GPU.

    Mide tiempos por separado:
      t_in      : transferencia CPU → GPU
      t_compute : convolución en GPU (puro cómputo)
      t_out     : transferencia GPU → CPU

    Parámetros
    ----------
    image    : np.ndarray (H, W) o (H, W, 3) — en CPU
    kernel   : np.ndarray (kH, kW)            — en CPU
    pad_mode : 'zero' | 'reflect'
    use_raw  : True = RawKernel, False = cupy.ndimage

    Retorna
    -------
    result    : np.ndarray resultado en CPU
    t_in      : float (s)
    t_compute : float (s)
    t_out     : float (s)
    """
    pad   = max(kernel.shape) // 2
    img_f = image.astype(np.float32)
    k_np  = kernel.astype(np.float32)

    # ── Transferencia CPU → GPU ──────────────────────────────────
    t0 = time.perf_counter()
    img_gpu = cp.array(img_f)
    k_gpu   = cp.array(k_np)
    cp.cuda.Stream.null.synchronize()
    t_in = time.perf_counter() - t0

    # ── Cómputo en GPU ───────────────────────────────────────────
    t0 = time.perf_counter()

    if img_gpu.ndim == 2:
        # Escala de grises — un solo canal
        if use_raw:
            result_gpu = _conv_channel_raw(img_gpu, k_gpu, pad, pad_mode)
        else:
            result_gpu = _conv_channel_ndimage(img_gpu, k_gpu, pad_mode)
    else:
        # Color RGB — aplicar por canal
        channels = []
        for c in range(img_gpu.shape[2]):
            ch = img_gpu[:, :, c]
            if use_raw:
                ch_out = _conv_channel_raw(ch, k_gpu, pad, pad_mode)
            else:
                ch_out = _conv_channel_ndimage(ch, k_gpu, pad_mode)
            channels.append(ch_out)
        result_gpu = cp.stack(channels, axis=2)

    cp.cuda.Stream.null.synchronize()
    t_compute = time.perf_counter() - t0

    # ── Transferencia GPU → CPU ──────────────────────────────────
    t0 = time.perf_counter()
    result = cp.asnumpy(result_gpu)
    cp.cuda.Stream.null.synchronize()
    t_out = time.perf_counter() - t0

    return result, t_in, t_compute, t_out


# ══════════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════

def run(input_path: str, kernel_name: str, pad_mode: str,
        output_dir: str, use_raw: bool = False) -> dict:
    """Aplica convolución GPU y guarda resultado. Retorna métricas."""
    img     = Image.open(input_path)
    image   = np.array(img)
    is_gray = image.ndim == 2
    H, W    = image.shape[:2]
    mode    = "gris" if is_gray else "color"
    impl    = "raw" if use_raw else "ndimage"
    kernel  = KERNELS[kernel_name]

    result, t_in, t_gpu, t_out = convolve2d_gpu(
        image, kernel, pad_mode, use_raw
    )
    t_total = t_in + t_gpu + t_out

    print(
        f"  [CUDA/{impl:7s}] {kernel_name:22s} "
        f"total={t_total:.4f}s  "
        f"(↑CPU→GPU={t_in:.4f}s | GPU={t_gpu:.4f}s | ↓GPU→CPU={t_out:.4f}s)"
    )

    # Guardar imagen resultado
    os.makedirs(output_dir, exist_ok=True)
    base    = os.path.splitext(os.path.basename(input_path))[0]
    out     = os.path.join(output_dir, f"{base}_{kernel_name}_{impl}_cuda.png")
    out_u8  = np.clip(result, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(out_u8)
    if is_gray:
        img_out = img_out.convert("L")
    img_out.save(out)
    print(f"    → {out}")

    return {
        "version": "cuda", "impl": impl,
        "image": os.path.basename(input_path),
        "size": f"{W}x{H}", "mode": mode, "kernel": kernel_name,
        "t_transfer_in_s":  round(t_in,  6),
        "t_compute_s":      round(t_gpu, 6),
        "t_transfer_out_s": round(t_out, 6),
        "time_s":           round(t_total, 6),
    }


# ══════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Convolución 2D CUDA/CuPy — Proyecto 3"
    )
    ap.add_argument("--input",       required=True)
    ap.add_argument("--kernel",      default="blur_3x3", choices=list(KERNELS))
    ap.add_argument("--padding",     default="zero", choices=["zero", "reflect"])
    ap.add_argument("--output",      default="../images/output")
    ap.add_argument("--all-kernels", action="store_true",
                    help="Aplica los 4 kernels a la misma imagen")
    ap.add_argument("--raw",         action="store_true",
                    help="Usar RawKernel CUDA en lugar de cupy.ndimage")
    args = ap.parse_args()

    # Mostrar info GPU al inicio
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    img_shape = np.array(Image.open(args.input)).shape
    H_px, W_px = img_shape[0], img_shape[1] if len(img_shape) > 1 else img_shape[0]
    impl_str = "RawKernel" if args.raw else "cupy.ndimage"

    print(f"\n{'═'*70}")
    print(f"  GPU    : {gpu_name}")
    print(f"  Imagen : {os.path.basename(args.input)}  ({W_px}×{H_px} px)")
    print(f"  Modo   : {impl_str}")
    print(f"{'═'*70}")

    kernels = list(KERNELS) if args.all_kernels else [args.kernel]
    results = [
        run(args.input, k, args.padding, args.output, args.raw)
        for k in kernels
    ]

    if len(results) > 1:
        t_total_all = sum(r["time_s"] for r in results)
        t_gpu_all   = sum(r["t_compute_s"] for r in results)
        print(f"\n  Total (incl. transferencias) : {t_total_all:.4f} s")
        print(f"  Solo cómputo GPU             : {t_gpu_all:.4f} s")
        print(f"  Overhead transferencia       : {t_total_all - t_gpu_all:.4f} s")
