# Proyecto 3 — Convolución 2D en CPU y GPU

**Computación Paralela y Distribuida**  
Ubuntu 24.04 · Miniconda · Python 3.11 · OpenMPI · CUDA (GTX 1650)

---

## Estructura del proyecto

```
proyecto3/
├── sequential/
│   └── conv2d_seq.py          ← Versión secuencial (NumPy + loops)
├── mpi/
│   └── conv2d_mpi.py          ← Versión paralela CPU (MPI + ghost rows)
├── cuda/
│   └── conv2d_cuda.py         ← Versión GPU (CuPy: ndimage + RawKernel)
├── utils/
│   └── generate_test_images.py← Generador de imágenes de prueba
├── benchmarks/
│   ├── benchmark.py           ← Ejecuta las 3 versiones y guarda CSV
│   ├── plot_results.py        ← Genera gráficos de rendimiento
│   ├── run_all.sh             ← Wrapper bash (benchmark + plots)
│   ├── resultados.csv         ← (se genera al correr benchmark.py)
│   └── plots/                 ← (gráficos generados)
├── images/
│   ├── input/                 ← Imágenes de entrada
│   └── output/                ← Resultados procesados
├── environment.yml
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Instalación del entorno (Ubuntu 24.04 + Miniconda)

```bash
# Crear entorno conda
conda create -n conv2d python=3.11 -y
conda activate conv2d

# Paquetes base + OpenMPI
conda install -c conda-forge numpy pillow matplotlib scipy openmpi mpi4py -y

# CuPy — verificar versión de CUDA primero
nvcc --version

pip install cupy-cuda11x   # si CUDA 11.x
# pip install cupy-cuda12x   # si CUDA 12.x
```

### Verificación rápida

```bash
conda activate conv2d
python -c "
import numpy as np; from mpi4py import MPI; import cupy as cp
print('NumPy :', np.__version__)
print('OpenMPI:', MPI.Get_library_version()[:30])
print('GPU   :', cp.cuda.runtime.getDeviceProperties(0)['name'])
"
```

---

## Paso 1 — Generar imágenes de prueba

```bash
cd utils
python generate_test_images.py
```

Crea 20 imágenes en `images/input/` (4 tamaños × 5 patrones):
- `gray_gradient`, `gray_checkerboard`, `gray_circles`
- `color_gradient`, `color_pattern`
- Tamaños: 256, 512, 1024, 2048 px

---

## Paso 2 — Versión secuencial

```bash
cd sequential

# Un kernel
python conv2d_seq.py --input ../images/input/gray_gradient_512x512.png \
                     --kernel blur_3x3

# Todos los kernels (más rápido con --numpy, didáctico con --loops)
python conv2d_seq.py --input ../images/input/color_pattern_1024x1024.png \
                     --all-kernels

# Padding reflect
python conv2d_seq.py --input ../images/input/gray_circles_512x512.png \
                     --kernel edge_detect_3x3 --padding reflect

# Con bucles explícitos (lento pero didáctico)
python conv2d_seq.py --input ../images/input/gray_gradient_256x256.png \
                     --kernel blur_3x3 --loops
```

### Kernels disponibles

| Flag | Tamaño | Efecto |
|------|--------|--------|
| `blur_3x3` | 3×3 | Suaviza (promedio de vecindad) |
| `sharpen_3x3` | 3×3 | Aumenta nitidez |
| `edge_detect_3x3` | 3×3 | Detecta contornos |
| `gaussian_5x5` | 5×5 | Suavizado gaussiano de alta calidad |

---

## Paso 3 — Versión MPI paralela

```bash
cd mpi

# 4 procesos, un kernel
mpirun -np 4 python conv2d_mpi.py \
    --input ../images/input/gray_gradient_512x512.png \
    --kernel blur_3x3

# 4 procesos, todos los kernels
mpirun -np 4 python conv2d_mpi.py \
    --input ../images/input/color_pattern_1024x1024.png \
    --all-kernels

# Probar con 1, 2, 4 procesos para medir speedup
for NP in 1 2 4; do
  mpirun -np $NP python conv2d_mpi.py \
    --input ../images/input/gray_gradient_512x512.png \
    --kernel gaussian_5x5
done
```

**Conceptos clave de la implementación MPI:**
- La imagen se divide en franjas horizontales (`Scatterv`)
- Cada proceso intercambia "filas fantasma" (ghost rows) con sus vecinos usando `Sendrecv`
- La convolución se aplica localmente por proceso
- Los resultados se reúnen con `Gatherv`

---

## Paso 4 — Versión CUDA/GPU

```bash
cd cuda

# Con cupy.ndimage (default)
python conv2d_cuda.py \
    --input ../images/input/gray_gradient_512x512.png \
    --kernel blur_3x3

# Todos los kernels
python conv2d_cuda.py \
    --input ../images/input/color_pattern_1024x1024.png \
    --all-kernels

# Con RawKernel CUDA personalizado
python conv2d_cuda.py \
    --input ../images/input/gray_circles_512x512.png \
    --kernel gaussian_5x5 --raw

# La salida muestra tiempos desglosados:
#   total=Xs  (↑CPU→GPU=Xs | GPU=Xs | ↓GPU→CPU=Xs)
```

---

## Paso 5 — Benchmark completo

```bash
cd benchmarks

# Benchmark completo (todas las versiones, kernels y tamaños)
bash run_all.sh

# Solo CPU (sin GPU)
bash run_all.sh --skip-cuda

# Solo imágenes de 256 y 512
bash run_all.sh --size 256 512

# Generar solo los gráficos (si el CSV ya existe)
python plot_results.py
python plot_results.py --size 1024 --mode color
```

Genera en `benchmarks/`:
- `resultados.csv` — tiempos, speedup y eficiencia
- `plots/01_tiempos_kernel_512_gris.png`
- `plots/02_speedup_mpi_512_gris.png`
- `plots/03_eficiencia_mpi_512_gris.png`
- `plots/04_escalabilidad_blur_3x3_gris.png`
- `plots/05_cuda_breakdown_512_gris.png`

---

## Paso 6 — Docker

```bash
# Construir imagen (CPU: secuencial + MPI)
docker build -t TU_USUARIO/conv2d-proyecto3 .

# Ejecutar con comando default (secuencial, todos los kernels)
docker run --rm TU_USUARIO/conv2d-proyecto3

# Ejecutar versión MPI dentro del contenedor
docker run --rm TU_USUARIO/conv2d-proyecto3 \
  -c "mpirun --allow-run-as-root -np 4 python mpi/conv2d_mpi.py \
      --input images/input/gray_gradient_512x512.png --kernel blur_3x3"

# Publicar en Docker Hub
docker login
docker push TU_USUARIO/conv2d-proyecto3
```

> **GPU en Docker:** requiere NVIDIA Container Toolkit instalado en el host.  
> `docker run --rm --gpus all TU_USUARIO/conv2d-proyecto3 cuda/conv2d_cuda.py ...`

---

## Métricas del informe

| Métrica | Fórmula |
|---------|---------|
| Speedup | S = T_secuencial / T_paralelo |
| Eficiencia | E = S / número_de_procesos |
| Overhead CUDA | T_total - T_gpu_puro |

---

## Troubleshooting

**`mpirun: command not found`**
```bash
conda activate conv2d
conda install -c conda-forge openmpi mpi4py -y
```

**`ModuleNotFoundError: cupy`**
```bash
nvcc --version         # ver versión CUDA
pip install cupy-cuda11x  # o cupy-cuda12x
```

**Imágenes de entrada no encontradas**
```bash
cd utils && python generate_test_images.py
```

**Error de memoria GPU en imágenes 2048×2048**
```bash
# Usar tamaños menores para la GTX 1650 (4 GB VRAM)
python cuda/conv2d_cuda.py --input images/input/gray_gradient_1024x1024.png --all-kernels
```
