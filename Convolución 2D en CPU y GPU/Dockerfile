# ──────────────────────────────────────────────────────────────────
# Dockerfile — Proyecto 3: Convolución 2D en CPU y GPU
# ──────────────────────────────────────────────────────────────────
# Imagen CPU (secuencial + MPI). Para GPU se necesita NVIDIA runtime.
#
# Construir:
#   docker build -t USUARIO/conv2d-proyecto3 .
#
# Ejecutar — secuencial (default):
#   docker run --rm USUARIO/conv2d-proyecto3
#
# Ejecutar — kernel específico:
#   docker run --rm USUARIO/conv2d-proyecto3 \
#     sequential/conv2d_seq.py \
#     --input images/input/gray_gradient_512x512.png \
#     --kernel edge_detect_3x3 --all-kernels
#
# Ejecutar — MPI con 4 procesos:
#   docker run --rm USUARIO/conv2d-proyecto3 \
#     -c "mpirun --allow-run-as-root -np 4 python mpi/conv2d_mpi.py \
#         --input images/input/gray_gradient_512x512.png --kernel blur_3x3"
#
# Publicar en Docker Hub:
#   docker push USUARIO/conv2d-proyecto3
# ──────────────────────────────────────────────────────────────────

FROM continuumio/miniconda3:latest

LABEL maintainer="Computación Paralela y Distribuida — Proyecto 3"
LABEL description="Convolución 2D: Secuencial | MPI | CUDA (GPU requiere NVIDIA runtime)"

ENV DEBIAN_FRONTEND=noninteractive

# Herramientas del sistema necesarias para OpenMPI
RUN apt-get update && apt-get install -y \
        build-essential \
        openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /proyecto3

# ── Crear entorno conda con las dependencias ──────────────────────
COPY environment.yml .
RUN conda env create -f environment.yml \
    && conda clean -afy

# ── Copiar código del proyecto ────────────────────────────────────
COPY sequential/ sequential/
COPY mpi/        mpi/
COPY cuda/       cuda/
COPY utils/      utils/
COPY benchmarks/ benchmarks/

# ── Crear directorios de imágenes y generar pruebas ──────────────
RUN mkdir -p images/input images/output

SHELL ["conda", "run", "-n", "conv2d", "/bin/bash", "-c"]
RUN python utils/generate_test_images.py

# ── Punto de entrada: Python dentro del entorno conda ────────────
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "conv2d", "python"]

# Comando por defecto: versión secuencial con todos los kernels
CMD ["sequential/conv2d_seq.py", \
     "--input",  "images/input/gray_gradient_512x512.png", \
     "--all-kernels"]
