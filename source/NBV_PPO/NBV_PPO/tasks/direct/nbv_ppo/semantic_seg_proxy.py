#!/usr/bin/env python3
"""
Semantic segmentation proxy — corre en conda env 'pointcept' (Python 3.8).

Protocolo stdin/stdout binario (big-endian):
  Leer:    uint32(N) + N×3 float32  (XYZ coordenadas world-frame)
  Escribir: N int32                  (labels 4-class: 0=Stem 1=Leaf 2=Tassel 3=Corn)

Aplica internamente:
  1. CenterShift(apply_z=True)  — igual que training
  2. Inferencia con 4c-xyz-nbv-w2
  3. height_prior post-procesado
"""

import sys
import os
import struct

import numpy as np

# NBV_POINTCEPT_DIR = clon de Pointcept con el experimento PTv3 entrenado.
MODEL_DIR = os.environ.get(
    "NBV_POINTCEPT_DIR", os.path.expanduser("~/Documents/pointtransform/Pointcept")
)
CFG_PATH  = 'exp/crops3d_maize/semseg-pt-v3-4c-xyz-nbv-w2/config.py'
WEIGHT    = 'exp/crops3d_maize/semseg-pt-v3-4c-xyz-nbv-w2/model/model_best.pth'
GRID_SIZE = 0.01

sys.path.insert(0, MODEL_DIR)
os.chdir(MODEL_DIR)

import torch
from pointcept.models import build_model
from pointcept.utils.config import Config

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def center_shift(coord: np.ndarray) -> np.ndarray:
    x_min, y_min, z_min = coord.min(0)
    x_max, y_max, _     = coord.max(0)
    shift = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, z_min], dtype=np.float32)
    return coord - shift


def height_prior(coord: np.ndarray, pred: np.ndarray,
                 tassel_top: float = 0.82, stem_bot: float = 0.12) -> np.ndarray:
    z = coord[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
    out = pred.copy()
    out[(z_norm < stem_bot)  & (pred == 1)] = 0   # Leaf → Stem en base
    out[(z_norm > tassel_top) & (pred == 1)] = 2  # Leaf → Tassel en punta
    return out


def load_model():
    cfg   = Config.fromfile(CFG_PATH)
    model = build_model(cfg.model).to(DEVICE)
    ckpt  = torch.load(WEIGHT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt.get('state_dict', ckpt), strict=False)
    model.eval()
    return model


@torch.no_grad()
def infer(model, coord: np.ndarray) -> np.ndarray:
    N   = len(coord)
    ct  = torch.from_numpy(coord).float().to(DEVICE)
    data = {
        'coord':     ct,
        'feat':      ct.clone(),
        'offset':    torch.tensor([N], dtype=torch.int64, device=DEVICE),
        'grid_size': torch.tensor(GRID_SIZE, dtype=torch.float32, device=DEVICE),
    }
    logits = model(data)['seg_logits'].cpu().numpy()
    return logits.argmax(1).astype(np.int32)


def read_exact(stream, n_bytes: int) -> bytes:
    buf = b''
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            raise EOFError('stdin cerrado')
        buf += chunk
    return buf


def main():
    sys.stderr.write('[seg-proxy] Cargando modelo...\n')
    sys.stderr.flush()
    model = load_model()
    sys.stderr.write(f'[seg-proxy] Modelo listo en {DEVICE}. Esperando nubes.\n')
    sys.stderr.flush()

    stdin  = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        # ── leer cabecera: N (uint32 big-endian) ────────────────────────
        hdr = read_exact(stdin, 4)
        N   = struct.unpack('!I', hdr)[0]

        # ── leer N×3 float32 big-endian ──────────────────────────────────
        raw   = read_exact(stdin, N * 3 * 4)
        coord = np.frombuffer(raw, dtype='>f4').reshape(N, 3).astype(np.float32)

        if N < 10:
            labels = np.zeros(N, dtype=np.int32)
        else:
            coord_norm = center_shift(coord)
            labels     = infer(model, coord_norm)
            labels     = height_prior(coord_norm, labels)

        # ── escribir N int32 big-endian ───────────────────────────────────
        stdout.write(labels.astype('>i4').tobytes())
        stdout.flush()


if __name__ == '__main__':
    main()
