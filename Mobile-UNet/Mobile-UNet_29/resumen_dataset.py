#!/usr/bin/env python3
"""
resumen_dataset.py
==================
Explica de dónde sale el número de recortes de un dataset ya generado (lee crops.csv y
escenas.csv del OUTPUT_DIR de generate_wildfire_dataset.py) y estima cuántos quedarían con
otros parámetros, sin volver a generar nada:

  * recortes por split y por tipo (positivo, bajo = borde, negativo, negativo_dificil)
  * redundancia: cuántas veces aparece en promedio cada píxel cubierto por los recortes de train
  * escenas que más recortes aportan
  * estimaciones: OVERLAP 0 en positivos, negativos sin traslape, negativos sin contar bordes,
    bordes con un mínimo de píxeles quemados

Toda la configuración está en el bloque CONFIGURACIÓN.
"""

import csv
import math
import os
from collections import Counter, defaultdict

import generate_wildfire_dataset as gen

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
DATA_DIR = gen.OUTPUT_DIR   # mismos parámetros que generate_wildfire_dataset.py
TILE = gen.TILE
NEG_RATIO = gen.NEG_RATIO
MIN_FIRE_BAJO = gen.MIN_FIRE_BAJO if gen.MIN_FIRE_BAJO > 0 else 0.005   # estimación: bordes con >= esta fracción
TOP_ESCENAS = 10
# =============================================================================


def leer_csv(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def celdas(crops, paso):
    """Celdas de paso x paso cubiertas por los recortes (para medir redundancia; sirve con cualquier OVERLAP)."""
    vistas = set()
    for c in crops:
        x, y = int(c["x"]), int(c["y"])
        for dy in range(0, TILE, paso):
            for dx in range(0, TILE, paso):
                vistas.add((c["escena"], (y + dy) // paso, (x + dx) // paso))
    return vistas


def sin_traslape(crops):
    """Selección voraz de recortes que no se traslapan (como haría NEG_SEPARACION = TILE)."""
    por_escena = defaultdict(list)
    for c in crops:
        por_escena[c["escena"]].append(c)
    total = 0
    for lista in por_escena.values():
        elegidos = []
        for c in sorted(lista, key=lambda c: (int(c["y"]), int(c["x"]))):
            y, x = int(c["y"]), int(c["x"])
            if all(abs(y - e[0]) >= TILE or abs(x - e[1]) >= TILE for e in elegidos):
                elegidos.append((y, x))
        total += len(elegidos)
    return total


def main():
    crops = leer_csv(os.path.join(DATA_DIR, "crops.csv"))
    escenas = {e["escena"]: e for e in leer_csv(os.path.join(DATA_DIR, "escenas.csv"))}
    print("=" * 78)
    print(f"Dataset: {DATA_DIR}  ({len(crops):,} recortes)")
    print("=" * 78)

    tipos = ["positivo", "bajo", "negativo", "negativo_dificil"]
    print(f"{'split':8s}" + "".join(f"{t:>18s}" for t in tipos) + f"{'total':>10s}")
    for split in ("train", "valid", "test"):
        cnt = Counter(c["tipo"] for c in crops if c["split"] == split)
        print(f"{split:8s}" + "".join(f"{cnt.get(t, 0):18,d}" for t in tipos) + f"{sum(cnt.values()):10,d}")

    train = [c for c in crops if c["split"] == "train"]
    pos = [c for c in train if c["tipo"] == "positivo"]
    bajos = [c for c in train if c["tipo"] == "bajo"]
    negs = [c for c in train if c["tipo"].startswith("negativo")]
    if not train:
        return

    # --- Redundancia (celdas de 16 px: cada recorte de 128 cubre 64) ---
    paso = 16
    for nombre, grupo in (("positivos+bordes", pos + bajos), ("negativos", negs)):
        if grupo:
            unicas = len(celdas(grupo, paso))
            r = len(grupo) * (TILE // paso) ** 2 / max(unicas, 1)
            print(f"\nRedundancia en train ({nombre}): cada zona aparece en promedio en {r:.1f} recortes")

    # --- Escenas que más aportan ---
    por_escena = Counter(c["escena"] for c in train)
    print(f"\nEscenas de train que más recortes aportan ({len(por_escena)} escenas):")
    for esc, n in por_escena.most_common(TOP_ESCENAS):
        e = escenas.get(esc, {})
        print(f"  {n:6,d}  {esc[:60]:60s} {e.get('ancho', '?')}x{e.get('alto', '?')} px, "
              f"{100 * float(e.get('fraccion_quemada') or 0):.1f}% quemado")
    top = sum(n for _, n in por_escena.most_common(max(1, len(por_escena) // 10)))
    print(f"  el 10% de escenas con más recortes aporta {100 * top / len(train):.0f}% de train")

    # --- Estimaciones ---
    pos0 = sin_traslape(pos + bajos)                  # ~ positivos+bordes que quedarían con OVERLAP 0
    bajos_min = sum(1 for c in bajos if float(c["porcentaje_quemado"]) >= 100 * MIN_FIRE_BAJO)
    neg_sin_tras = sin_traslape(negs)
    print("\nEstimaciones para train (valid/test exhaustivos no cambian):")
    print(f"  actual                                     {len(train):8,d}")
    print(f"  negativos sin traslape entre sí            {len(pos) + len(bajos) + min(len(negs), neg_sin_tras):8,d}"
          f"   (negativos {len(negs):,} -> ~{neg_sin_tras:,})")
    n_neg_pos = math.ceil(NEG_RATIO * len(pos))
    print(f"  negativos = {NEG_RATIO:g} x positivos (sin bordes)     "
          f"{len(pos) + len(bajos) + min(len(negs), n_neg_pos):8,d}")
    print(f"  bordes con >= {100 * MIN_FIRE_BAJO:.1f}% quemado               "
          f"{len(pos) + bajos_min + len(negs):8,d}   (bordes {len(bajos):,} -> {bajos_min:,})")
    pos0_reales = sin_traslape(pos)
    neg0 = min(neg_sin_tras, math.ceil(NEG_RATIO * pos0_reales))
    print(f"  OVERLAP 0 (positivos, bordes y negativos)  {pos0 + neg0:8,d}   "
          f"(positivos+bordes {len(pos) + len(bajos):,} -> ~{pos0:,}, negativos -> ~{neg0:,})")
    print("=" * 78)


if __name__ == "__main__":
    main()
