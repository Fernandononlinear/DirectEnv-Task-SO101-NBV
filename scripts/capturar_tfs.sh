#!/bin/bash

# Script para capturar TFs de ROS2 a archivo
# Uso: ./capturar_tfs.sh

OUTPUT_DIR="${NBV_ROOT:-$HOME/NBV/NBV_PPO}"
TF_FILE="$OUTPUT_DIR/tf_dinamico.txt"
TF_STATIC_FILE="$OUTPUT_DIR/tf_estatico.txt"
ALL_TF_FILE="$OUTPUT_DIR/todos_los_tfs.txt"

echo "=========================================" > $TF_FILE
echo "CAPTURA DE TF DINÁMICO (/tf)" >> $TF_FILE
echo "Fecha: $(date)" >> $TF_FILE
echo "=========================================" >> $TF_FILE
echo "" >> $TF_FILE

echo "=========================================" > $TF_STATIC_FILE
echo "CAPTURA DE TF ESTÁTICO (/tf_static)" >> $TF_STATIC_FILE
echo "Fecha: $(date)" >> $TF_STATIC_FILE
echo "=========================================" >> $TF_STATIC_FILE
echo "" >> $TF_STATIC_FILE

echo "=========================================" > $ALL_TF_FILE
echo "CAPTURA DE TODOS LOS TFS (/tf + /tf_static)" >> $ALL_TF_FILE
echo "Fecha: $(date)" >> $ALL_TF_FILE
echo "=========================================" >> $ALL_TF_FILE
echo "" >> $ALL_TF_FILE

echo "[INFO] Capturando TFs..."
echo "[INFO] Archivos de salida:"
echo "  - $TF_FILE"
echo "  - $TF_STATIC_FILE"
echo "  - $ALL_TF_FILE"
echo ""
echo "[INFO] Presiona Ctrl+C para detener..."
echo ""

# Capturar ambos temas simultáneamente (sin --max-msgs, usar timeout)
(timeout 60 ros2 topic echo /tf 2>&1 | tee -a $TF_FILE $ALL_TF_FILE) &
(timeout 60 ros2 topic echo /tf_static 2>&1 | tee -a $TF_STATIC_FILE $ALL_TF_FILE) &

# Esperar a que el usuario cancele o terminen
wait
