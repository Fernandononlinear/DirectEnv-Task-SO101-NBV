#!/bin/bash

# Script simple para capturar TFs a archivo
# Uso: ./capturar_tf_simple.sh

OUTPUT_FILE="${NBV_ROOT:-$HOME/NBV/NBV_PPO}/tf_captura.txt"

echo "=========================================" > $OUTPUT_FILE
echo "CAPTURA DE TFS - $(date)" >> $OUTPUT_FILE
echo "=========================================" >> $OUTPUT_FILE
echo "" >> $OUTPUT_FILE

echo "[INFO] Capturando /tf (Ctrl+C para detener)..."
echo "[INFO] Guardando en: $OUTPUT_FILE"

# Capturar TF dinámico (sin --max-msgs, usar timeout)
timeout 60 ros2 topic echo /tf 2>&1 | tee -a $OUTPUT_FILE

echo "" >> $OUTPUT_FILE
echo "=========================================" >> $OUTPUT_FILE
echo "CAPTURA COMPLETADA" >> $OUTPUT_FILE
echo "=========================================" >> $OUTPUT_FILE

echo "[INFO] Captura completada. Ver: $OUTPUT_FILE"
