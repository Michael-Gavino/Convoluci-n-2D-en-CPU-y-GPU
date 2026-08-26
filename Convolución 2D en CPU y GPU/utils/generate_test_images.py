"""
Genera imágenes sintéticas de prueba en distintos tamaños.
Crea patrones útiles para evaluar visualmente cada kernel:
  - Gradiente    → muestra bien el efecto de blur/gaussian
  - Ajedrez      → perfecto para edge_detect
  - Círculos     → muestra todos los kernels claramente
  - Color vivo   → para pruebas con imágenes RGB

Uso:
    python generate_test_images.py
"""

import numpy as np
from PIL import Image
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "images", "input")
SIZES = [256, 512, 1024, 2048]


def make_gradient_gray(size):
    """Gradiente diagonal suave — muestra bien el blur."""
    x = np.linspace(0, 255, size, dtype=np.float32)
    y = np.linspace(0, 255, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    return ((xx + yy) / 2).astype(np.uint8)


def make_checkerboard(size, tile=None):
    """Tablero de ajedrez — ideal para detección de bordes."""
    if tile is None:
        tile = max(16, size // 16)
    idx = np.arange(size)
    ix, iy = np.meshgrid(idx // tile, idx // tile)
    return ((ix + iy) % 2 * 255).astype(np.uint8)


def make_circles_gray(size):
    """Círculos concéntricos — muestra todos los kernels."""
    cx, cy = size // 2, size // 2
    x = np.arange(size) - cx
    y = np.arange(size) - cy
    xx, yy = np.meshgrid(x, y)
    dist = np.sqrt(xx**2 + yy**2)
    # Patrón sinusoidal radial con ruido leve
    img = np.sin(dist * 0.12) * 110 + 128
    noise = np.random.default_rng(42).normal(0, 5, (size, size))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_color_gradient(size):
    """Gradiente RGB — rojo→verde en eje X, azul constante."""
    x = np.linspace(0, 255, size, dtype=np.float32)
    y = np.linspace(0, 255, size, dtype=np.float32)
    R, _ = np.meshgrid(x, np.zeros(size))
    _, G = np.meshgrid(np.zeros(size), y)
    B = np.full((size, size), 80, dtype=np.float32)
    return np.stack([R, G, B], axis=2).astype(np.uint8)


def make_color_pattern(size):
    """Patrón de círculos coloreados — RGB con frecuencias distintas."""
    cx, cy = size // 2, size // 2
    x = np.arange(size) - cx
    y = np.arange(size) - cy
    xx, yy = np.meshgrid(x, y)
    dist = np.sqrt(xx**2 + yy**2)
    R = (np.sin(dist * 0.08) * 110 + 128).astype(np.uint8)
    G = (np.cos(dist * 0.06) * 110 + 128).astype(np.uint8)
    B = (np.sin(dist * 0.10 + np.pi) * 110 + 128).astype(np.uint8)
    return np.stack([R, G, B], axis=2)


# ──────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
total = 0

for size in SIZES:
    # Escala de grises
    for name, fn in [
        ("gray_gradient",    make_gradient_gray),
        ("gray_checkerboard",make_checkerboard),
        ("gray_circles",     make_circles_gray),
    ]:
        arr = fn(size)
        path = os.path.join(OUTPUT_DIR, f"{name}_{size}x{size}.png")
        Image.fromarray(arr, "L").save(path)
        total += 1

    # Color RGB
    for name, fn in [
        ("color_gradient", make_color_gradient),
        ("color_pattern",  make_color_pattern),
    ]:
        arr = fn(size)
        path = os.path.join(OUTPUT_DIR, f"{name}_{size}x{size}.png")
        Image.fromarray(arr, "RGB").save(path)
        total += 1

    print(f"  ✓ {size}×{size} — 3 grises + 2 color")

print(f"\n{total} imágenes guardadas en: {OUTPUT_DIR}/")
