#!/bin/bash
# launch_nbv.sh — VERSIÓN FINAL (rutas confirmadas por diagnóstico)
#
# Problema encontrado:
#   - /opt/ros/jazzy (Python 3.12) está en PYTHONPATH y LD_LIBRARY_PATH
#   - Isaac Sim corre Python 3.11 → rclpy de jazzy no carga
#   - Solución: usar las libs internas humble del bridge (Python 3.11, FUNCIONA)

BRIDGE_BASE="/home/fondecyt/isaacsim/exts/isaacsim.ros2.bridge"

# ── 1. Limpiar Jazzy del PYTHONPATH ──────────────────────────
export PYTHONPATH=$(echo "$PYTHONPATH" | tr ':' '\n' \
    | grep -v "jazzy" \
    | grep -v "python3.12" \
    | tr '\n' ':' | sed 's/:$//')

# ── 2. Limpiar Jazzy del LD_LIBRARY_PATH ─────────────────────
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' \
    | grep -v "jazzy" \
    | tr '\n' ':' | sed 's/:$//')

# ── 3. Inyectar Humble interno (confirmado por diagnóstico) ──
export PYTHONPATH="${BRIDGE_BASE}/humble/rclpy:${PYTHONPATH}"
export LD_LIBRARY_PATH="${BRIDGE_BASE}/humble/lib:${LD_LIBRARY_PATH}"

# ── 4. Variables ROS2 ─────────────────────────────────────────
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# ── 5. Verificación rápida ────────────────────────────────────
echo "══════════════════════════════════════════"
echo "  NBV Launch — ROS2 Humble (bridge Isaac)"
echo "══════════════════════════════════════════"

python -c "
import sys, rclpy
print(f'  ✅ rclpy OK  |  Python {sys.version.split()[0]}')
print(f'     {rclpy.__file__}')
" 2>/dev/null || echo "  ⚠️  rclpy NO cargó — revisar rutas"

echo "══════════════════════════════════════════"
echo ""

# ── 6. Lanzar ────────────────────────────────────────────────
python scripts/skrl/train.py --task Template-Nbv-Ppo-Direct-v0 "$@"