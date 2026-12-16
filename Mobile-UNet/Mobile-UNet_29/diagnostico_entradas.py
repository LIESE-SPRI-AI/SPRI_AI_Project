#!/usr/bin/env python3
"""
diagnostico_entradas.py
=======================
Verifica que las imágenes de INFERENCIA estén en la misma escala que los recortes con los que se
ENTRENÓ cada modelo. Es la causa más común de que un modelo que valida bien prediga basura en las
escenas completas (todo quemado, o justo lo contrario de la referencia).

Por cada dataset y cada *_Merged.tif muestra, por banda, la mediana y el p99 de los valores del
archivo (píxeles válidos), si parece estirado por banda a 0-65535 (generador viejo) y qué escala
habría elegido el modo "auto".

Lectura del resultado:
  * Las medianas de inferencia deben parecerse (factor < 2.5) a las del dataset del modelo.
  * DN reales de Sentinel-2 L2A: R/G/B suelen tener mediana de 200 a 2000 y NIR de 1500 a 4000.
  * Estirado: medianas de miles a decenas de miles y máximos en 65535 en todas las bandas.

No necesita torch. Toda la configuración está en el bloque CONFIGURACIÓN.
"""

import glob
import json
import os
import random

import numpy as np

import wildfire_common as wc

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
DATASETS = {                                   # nombre -> DATA_DIR de entrenamiento
    "dataset1 (MbUN-23)": wc.ruta_proyecto("Mobile-UNet/Mobile-UNet_1", "data"),
    "Mobile-UNet_29": wc.ruta_proyecto("Mobile-UNet/Mobile-UNet_29", "data"),
}
LISTA = "train.txt"
N_RECORTES = 200
ENTRADAS = [wc.ruta_proyecto("Inferencias", "Input_DN", "*_Merged.tif")]   # Input = estirados (MbUN-23)
ORDEN_BANDAS_TIFF = ("B04", "B03", "B02", "B08")
TOLERANCIA = 2.5
SEED = 0
# =============================================================================


def resumen(stack, nodata):
    v = stack[:, ~nodata] if (~nodata).any() else stack.reshape(stack.shape[0], -1)
    v = v[:, ::max(1, v.shape[1] // 200000)]
    return ([float(np.median(b)) for b in v], [float(np.percentile(b, 99)) for b in v],
            [float(b.max()) for b in v])


def perfil_dataset(data_dir):
    lista = os.path.join(data_dir, LISTA)
    if not os.path.isfile(lista):
        return None, f"no existe {lista}"
    orden = wc.BAND_ORDER
    ruta_cfg = os.path.join(data_dir, "config.json")
    if os.path.isfile(ruta_cfg):
        with open(ruta_cfg, encoding="utf-8") as f:
            orden = tuple(json.load(f).get("orden_bandas") or orden)
    with open(lista) as f:
        nombres = [l.strip() for l in f if l.strip()]
    random.Random(SEED).shuffle(nombres)
    capas, maximos, dtypes = [[] for _ in orden], np.zeros(len(orden)), set()
    for n in nombres[:N_RECORTES]:
        ruta = os.path.join(data_dir, "Images", n)
        if not os.path.exists(ruta):
            continue
        arr, _ = wc.leer_raster(ruta)
        dtypes.add(str(arr.dtype))
        arr = arr[:len(orden)].astype(np.float32)
        validos = (arr != 0).any(axis=0)
        for b in range(len(orden)):
            capas[b].append(arr[b][validos][::5])
        maximos = np.maximum(maximos, arr.reshape(len(orden), -1).max(axis=1))
    if not capas[0]:
        return None, "sin recortes legibles"
    v = [np.concatenate(c) for c in capas]
    return {"orden": tuple(orden), "p50": [float(np.median(x)) for x in v],
            "p99": [float(np.percentile(x, 99)) for x in v], "max": maximos.tolist(),
            "dtype": ",".join(sorted(dtypes))}, ""


def parece_estirado(p50, p99, maximos, orden):
    vis = [a for b, a in zip(orden, p50) if b in ("B02", "B03", "B04")]
    return (bool(vis) and float(np.median(vis)) > 6000) or max(p99) > 20000 or min(maximos) >= 65000


def fila(nombre, orden, p50, p99, maximos, extra=""):
    bandas = "  ".join(f"{b} {a:6.0f}/{c:6.0f}" for b, a, c in zip(orden, p50, p99))
    tipo = "ESTIRADO" if parece_estirado(p50, p99, maximos, orden) else "DN"
    print(f"  {nombre[:38]:38s} {tipo:9s} {bandas}  {extra}")


def main():
    print("=" * 120)
    print("Valores del archivo por banda: mediana/p99 (píxeles válidos)")
    print("=" * 120)
    perfiles = {}
    print("DATASETS DE ENTRENAMIENTO")
    for nombre, d in DATASETS.items():
        p, err = perfil_dataset(d)
        if p is None:
            print(f"  {nombre[:38]:38s} -- {err}")
            continue
        perfiles[nombre] = p
        fila(nombre, p["orden"], p["p50"], p["p99"], p["max"], p["dtype"])

    print("\nIMÁGENES DE INFERENCIA")
    rutas = sorted({r for patron in ENTRADAS for r in glob.glob(patron)})
    if not rutas:
        print(f"  no se encontraron {ENTRADAS}")
    for ruta in rutas:
        arr, _ = wc.leer_raster(ruta)
        stack = arr[:len(ORDEN_BANDAS_TIFF)].astype(np.float32)
        nodata = (stack == 0).all(axis=0)
        p50, p99, maximos = resumen(stack, nodata)
        modo, _ = wc.detectar_escala(stack, ~nodata, arr.dtype)
        fila(os.path.basename(ruta), ORDEN_BANDAS_TIFF, p50, p99, maximos, f"auto habría usado '{modo}'")
        for nombre, p in perfiles.items():
            ratios = [a / max(b, 1e-6) for bnd, a in zip(ORDEN_BANDAS_TIFF, p50)
                      for bb, b in zip(p["orden"], p["p50"]) if bnd == bb]
            fuera = [r for r in ratios if r > TOLERANCIA or r < 1 / TOLERANCIA]
            estado = "OK" if not fuera else "NO COINCIDE"
            print(f"      vs {nombre:30s} factor {', '.join(f'{r:.2f}' for r in ratios):32s} {estado}")
    print("=" * 120)
    print("Un modelo solo sirve con entradas en la misma escala que su dataset (factor entre "
          f"{1 / TOLERANCIA:.1f} y {TOLERANCIA}).")


if __name__ == "__main__":
    main()
