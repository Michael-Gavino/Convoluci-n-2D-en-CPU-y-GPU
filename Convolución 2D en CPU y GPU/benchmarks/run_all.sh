#!/usr/bin/env bash
# run_all.sh — Wrapper del benchmark del Proyecto 3
# Ejecuta benchmark.py y luego plot_results.py
#
# Uso:
#   cd benchmarks
#   bash run_all.sh
#   bash run_all.sh --skip-cuda       # sin GPU
#   bash run_all.sh --size 256 512    # solo esos tamaños

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Proyecto 3 — Benchmark Convolución 2D"
echo "════════════════════════════════════════════════════════"

# Pasar todos los argumentos a benchmark.py
python "$SCRIPT_DIR/benchmark.py" "$@"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Generando gráficos..."
echo "════════════════════════════════════════════════════════"
python "$SCRIPT_DIR/plot_results.py"

echo ""
echo "  Benchmark completo."
echo "  CSV     → benchmarks/resultados.csv"
echo "  Gráficos → benchmarks/plots/"
echo ""
