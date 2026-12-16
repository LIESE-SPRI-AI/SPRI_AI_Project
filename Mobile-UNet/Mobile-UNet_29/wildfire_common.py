"""
wildfire_common.py
==================
Funciones compartidas por generate_wildfire_dataset.py, trainModelWildfire3D4B.py,
predict_segmentation.py y revisar_zips.py. Tenerlas en un solo lugar garantiza que el
preprocesamiento sea IDÉNTICO al generar el dataset, al entrenar y al predecir.

Convenciones del proyecto
-------------------------
* Rutas: la raíz del proyecto se lee de la variable BASE_DIR del archivo .env
  (p. ej. BASE_DIR=/home/liese2/SPRI_AI_project) y se usa con ruta_proyecto("Dataset", ...).
* Orden de bandas por defecto: B04, B03, B02, B08  ->  R, G, B, NIR.
  Se pueden agregar más bandas (B8A, B11, B12...) si los zips las traen.
* Imágenes guardadas en DN de Sentinel-2 L2A: reflectancia * 10000 (uint16).
  NO se estira cada banda con su min/max (eso rompe la relación entre bandas).
* Índices espectrales (NDVI, BAI, NBR...) NO se guardan en el dataset: se calculan al
  vuelo con construir_entrada(), igual en entrenamiento y en predicción.
* Máscaras de 1 banda uint8:  0 = sin quemado, 1 = quemado, 255 = sin dato
  (se ignora en la pérdida y en las métricas).
* Las máscaras "antiguas" de 3 bandas (rojo = incendio) se siguen leyendo.

No depende de torch: se puede usar y probar sin GPU.
"""

import math
import os
import re
import shutil
import sys
import warnings
import zipfile

import numpy as np

try:
    import rasterio
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window
    from rasterio.windows import transform as window_transform
    HAS_RASTERIO = True
except ImportError:  # modo degradado: sin georreferencia (útil para pruebas)
    HAS_RASTERIO = False

BAND_ORDER = ("B04", "B03", "B02", "B08")          # R, G, B, NIR (orden por defecto / checkpoints viejos)
BAND_EXTS = (".tif", ".tiff", ".jp2")
MASK_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".jp2")
IGNORE_INDEX = 255
DEFAULT_MASK_KEYWORDS = ("burnedarea", "burntarea", "burnedareadetection", "burned", "burnt")

# Factores para convertir lo que venga en el archivo a DN (reflectancia*10000)
ESCALAS = {
    "dn": 1.0,                      # ya viene en DN (EO Browser TIFF 16 bits "Raw")
    "reflectancia": 10000.0,        # float 0..1 (EO Browser TIFF 32 bits float)
    "8bit": 10000.0 / 255.0,        # uint8 0..255 (pierde rango dinámico, no recomendado)
    "16bit_completo": 10000.0 / 65535.0,  # 0..1 mapeado a 0..65535
}


# ---------------------------------------------------------------------------
# Rutas del proyecto (.env)
# ---------------------------------------------------------------------------

VAR_ENTORNO_BASE = "BASE_DIR"          # nombre de la variable en .env con la raíz del proyecto
DIR_CODIGO = os.path.dirname(os.path.abspath(__file__))


def _buscar_env():
    """Primer .env subiendo desde la carpeta del código y desde el directorio actual."""
    for inicio in (DIR_CODIGO, os.getcwd()):
        d = os.path.abspath(inicio)
        while True:
            cand = os.path.join(d, ".env")
            if os.path.isfile(cand):
                return cand
            padre = os.path.dirname(d)
            if padre == d:
                break
            d = padre
    return None


def cargar_env():
    """Carga el .env (python-dotenv si está instalado; si no, un lector simple). No sobreescribe
    variables que ya existan en el entorno."""
    ruta = _buscar_env()
    if ruta is None:
        return None
    try:
        from dotenv import load_dotenv
        load_dotenv(ruta, override=False)
    except ImportError:
        with open(ruta, encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea or linea.startswith("#") or "=" not in linea:
                    continue
                clave, valor = linea.split("=", 1)
                clave = clave.strip().removeprefix("export ").strip()
                valor = valor.strip().strip('"').strip("'")
                os.environ.setdefault(clave, valor)
    return ruta


cargar_env()


def ruta_proyecto(*partes):
    """os.getenv('BASE_DIR') + partes. Falla con un mensaje claro si BASE_DIR no está definido."""
    base = os.getenv(VAR_ENTORNO_BASE)
    if not base:
        # SystemExit(2) = error de configuración: run_training.sh no reintenta
        print(f"ERROR: no está definida la variable {VAR_ENTORNO_BASE}. Agrégala al archivo .env, p. ej.\n"
              f"  {VAR_ENTORNO_BASE}=/home/<usuario>/SPRI_AI_project", file=sys.stderr)
        raise SystemExit(2)
    return os.path.join(os.path.expanduser(base), *partes)


# ---------------------------------------------------------------------------
# Utilidades de nombres y archivos
# ---------------------------------------------------------------------------

def normalizar_nombre(texto):
    """Minúsculas y sin separadores: 'Burned_Area-Detection' -> 'burnedareadetection'."""
    return re.sub(r"[^a-z0-9]", "", texto.lower())


def nombre_seguro(texto):
    """Convierte un nombre de zip en un identificador seguro para archivos."""
    limpio = re.sub(r"[^A-Za-z0-9_-]+", "_", texto).strip("_")
    return limpio or "escena"


def _regex_banda(banda):
    # 'B02' no debe coincidir con 'B021' ni con 'B8A'; tolera 'B2' en algunos productos
    num = banda[1:]
    variantes = {num, num.lstrip("0") or "0"}
    alternativas = "|".join(sorted(variantes, key=len, reverse=True))
    return re.compile(r"(?<![a-z0-9])b(?:" + alternativas + r")(?![0-9a-z])")


def listar_archivos(raiz):
    """Lista recursiva (los zips de EO Browser a veces traen subcarpetas)."""
    salida = []
    for carpeta, _, archivos in os.walk(raiz):
        for a in archivos:
            if a.startswith(".") or a.endswith(".aux.xml"):
                continue
            salida.append(os.path.join(carpeta, a))
    return sorted(salida)


def _es_basura(ruta):
    base = os.path.basename(ruta)
    return (not base or base.startswith(".") or base.endswith(".aux.xml")
            or "__MACOSX" in ruta.replace("\\", "/").split("/"))


def clasificar_rutas(archivos, palabras_mascara=DEFAULT_MASK_KEYWORDS, bandas=BAND_ORDER):
    """
    Decide, solo por nombre, cuál archivo es cada banda y cuál es la capa de área quemada.
    Sirve igual para rutas en disco que para nombres dentro de un zip.

    Devuelve dict con:
      'bandas': {'B04': ruta, ...}  (solo las encontradas)
      'mascara': ruta o None
      'avisos': lista de textos
    """
    archivos = [a for a in archivos if not _es_basura(a)]
    avisos = []
    claves = [normalizar_nombre(k) for k in palabras_mascara]

    candidatos_mascara = []
    for ruta in archivos:
        base = os.path.basename(ruta)
        ext = os.path.splitext(base)[1].lower()
        if ext in MASK_EXTS and any(k in normalizar_nombre(base) for k in claves):
            candidatos_mascara.append(ruta)
    # Preferir TIFF sobre JPG/PNG (sin compresión con pérdida)
    candidatos_mascara.sort(key=lambda r: (os.path.splitext(r)[1].lower() not in (".tif", ".tiff"), r))
    mascara = candidatos_mascara[0] if candidatos_mascara else None
    if len(candidatos_mascara) > 1:
        avisos.append(f"{len(candidatos_mascara)} archivos de máscara; se usa {os.path.basename(mascara)}")

    encontradas = {}
    for banda in bandas:
        rx = _regex_banda(banda)
        cands = []
        for ruta in archivos:
            if ruta in candidatos_mascara:
                continue
            base = os.path.basename(ruta)
            ext = os.path.splitext(base)[1].lower()
            if ext in BAND_EXTS and rx.search(base.lower()):
                cands.append(ruta)
        if not cands:
            continue
        # Preferir las versiones "Raw" (valores físicos) sobre visualizaciones
        cands.sort(key=lambda r: ("raw" not in normalizar_nombre(os.path.basename(r)), r))
        encontradas[banda] = cands[0]
        if len(cands) > 1:
            avisos.append(f"{banda}: {len(cands)} candidatos, se usa {os.path.basename(cands[0])}")

    return {"bandas": encontradas, "mascara": mascara, "avisos": avisos}


def buscar_archivos_escena(raiz, palabras_mascara=DEFAULT_MASK_KEYWORDS, bandas=BAND_ORDER):
    """Como clasificar_rutas, pero recorriendo una carpeta (incluye 'archivos' para diagnosticar)."""
    archivos = listar_archivos(raiz)
    resultado = clasificar_rutas(archivos, palabras_mascara, bandas)
    resultado["archivos"] = [os.path.relpath(a, raiz) for a in archivos]
    return resultado


_RX_BANDAS_S2 = re.compile(r"(?<![a-z0-9])(b0?[1-9]|b1[0-2]|b8a|scl|clm|cld|snw)(?![0-9a-z])")


def bandas_presentes(archivos):
    """Todas las bandas Sentinel-2 reconocibles por nombre (B01..B12, B8A, SCL, CLM...)."""
    encontradas = set()
    for a in archivos:
        if _es_basura(a):
            continue
        for m in _RX_BANDAS_S2.findall(os.path.basename(a).lower()):
            m = m.upper()
            if m[0] == "B" and len(m) == 2:
                m = "B0" + m[1]
            encontradas.add(m)
    return encontradas


def fecha_de_nombre(nombre):
    """Fecha de adquisición a partir del nombre de EO Browser (AAAA-MM-DD) o SAFE (AAAAMMDDT)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", nombre)
    if m:
        return m.group(1)
    m = re.search(r"(?<!\d)(\d{4})(\d{2})(\d{2})T\d", nombre)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def extraer_zip_seguro(ruta_zip, destino, anidados=True):
    """Extrae un zip evitando rutas fuera de 'destino' (zip slip). Extrae zips anidados (1 nivel)."""
    destino_abs = os.path.abspath(destino)
    with zipfile.ZipFile(ruta_zip, "r") as zf:
        for miembro in zf.infolist():
            nombre = miembro.filename
            # Los ':' de los nombres de EO Browser dan problemas en algunos sistemas
            nombre_local = nombre.replace(":", "_")
            ruta_final = os.path.abspath(os.path.join(destino_abs, nombre_local))
            if not ruta_final.startswith(destino_abs + os.sep) and ruta_final != destino_abs:
                raise ValueError(f"Ruta sospechosa dentro del zip: {nombre}")
            if miembro.is_dir():
                os.makedirs(ruta_final, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(ruta_final), exist_ok=True)
            with zf.open(miembro) as src, open(ruta_final, "wb") as dst:
                shutil.copyfileobj(src, dst)
    if anidados:
        for ruta in listar_archivos(destino_abs):
            if ruta.lower().endswith(".zip"):
                sub = os.path.splitext(ruta)[0]
                os.makedirs(sub, exist_ok=True)
                extraer_zip_seguro(ruta, sub, anidados=False)
                os.remove(ruta)


# ---------------------------------------------------------------------------
# Lectura / escritura raster
# ---------------------------------------------------------------------------

def _meta_vacia(dtype):
    return {"transform": None, "crs": None, "nodata": None, "dtype": str(dtype),
            "georef": False, "alpha": None}


def leer_raster(ruta):
    """
    Lee un raster como (C, H, W) en su tipo original.
    meta: transform, crs, nodata, dtype, georef, alpha (índice de la banda alfa o None)
    """
    ext = os.path.splitext(ruta)[1].lower()
    if HAS_RASTERIO:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(ruta) as src:
                arr = src.read()
                alpha = None
                try:
                    ci = list(src.colorinterp)
                    if ColorInterp.alpha in ci:
                        alpha = ci.index(ColorInterp.alpha)
                except Exception:
                    pass
                georef = src.crs is not None
                meta = {
                    "transform": src.transform if georef else None,
                    "crs": src.crs if georef else None,
                    "nodata": src.nodata,
                    "dtype": str(arr.dtype),
                    "georef": georef,
                    "alpha": alpha,
                }
        return arr, meta

    # --- Respaldo sin rasterio (sin georreferencia) ---
    if ext in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(ruta) as tf:
            serie = tf.series[0]
            arr = serie.asarray()
            ejes = serie.axes
        if arr.ndim == 2:
            arr = arr[None]
        elif ejes.endswith("S"):
            arr = np.moveaxis(arr, -1, 0)
        return np.ascontiguousarray(arr), _meta_vacia(arr.dtype)
    from PIL import Image
    with Image.open(ruta) as im:
        modo = im.mode
        arr = np.array(im)
    arr = arr[None] if arr.ndim == 2 else np.moveaxis(arr, -1, 0)
    meta = _meta_vacia(arr.dtype)
    if modo in ("RGBA", "LA"):
        meta["alpha"] = arr.shape[0] - 1
    return np.ascontiguousarray(arr), meta


def escribir_raster(ruta, arr, meta=None, nodata=None):
    """Escribe (C, H, W) o (H, W) como GeoTIFF comprimido (georreferenciado si meta lo permite)."""
    if arr.ndim == 2:
        arr = arr[None]
    meta = meta or {}
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    if HAS_RASTERIO:
        perfil = {
            "driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2],
            "count": arr.shape[0], "dtype": arr.dtype.name, "compress": "deflate",
        }
        if arr.dtype.kind in "iu":
            perfil["predictor"] = 2
        if meta.get("georef") and meta.get("transform") is not None:
            perfil["crs"] = meta["crs"]
            perfil["transform"] = meta["transform"]
        if nodata is not None:
            perfil["nodata"] = nodata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(ruta, "w", **perfil) as dst:
                dst.write(arr)
        return
    import tifffile
    tifffile.imwrite(ruta, arr, photometric="minisblack", planarconfig="separate",
                     compression="zlib")


def transform_de_ventana(meta, x, y, ancho, alto):
    """Meta georreferenciada para un recorte que empieza en columna x, fila y."""
    nueva = dict(meta)
    if HAS_RASTERIO and meta.get("georef") and meta.get("transform") is not None:
        nueva["transform"] = window_transform(Window(x, y, ancho, alto), meta["transform"])
    return nueva


def bounds_wgs84(meta, alto, ancho):
    """(oeste, sur, este, norte) en EPSG:4326, o None si no hay georreferencia."""
    if not (HAS_RASTERIO and meta.get("georef") and meta.get("transform") is not None):
        return None
    t = meta["transform"]
    xs = [t.c, t.c + t.a * ancho]
    ys = [t.f, t.f + t.e * alto]
    try:
        return tuple(transform_bounds(meta["crs"], "EPSG:4326", min(xs), min(ys), max(xs), max(ys)))
    except Exception:
        return None


def _mismo_grid(meta_a, forma_a, meta_b, forma_b):
    if tuple(forma_a) != tuple(forma_b):
        return False
    if meta_a.get("georef") and meta_b.get("georef"):
        if meta_a["crs"] != meta_b["crs"]:
            return False
        return meta_a["transform"].almost_equals(meta_b["transform"], precision=1e-6)
    return True


def remuestrear(arr2d, meta_src, forma_dst, meta_dst, vecino_mas_cercano, nodata=None):
    """Lleva una banda 2D a la rejilla de referencia (reproyecta si hay georreferencia)."""
    import cv2
    alto, ancho = forma_dst
    georef = (HAS_RASTERIO and meta_src.get("georef") and meta_dst.get("georef"))
    if georef:
        relleno = nodata if nodata is not None else 0
        dst = np.full((alto, ancho), relleno, dtype=arr2d.dtype)
        reproject(
            source=arr2d, destination=dst,
            src_transform=meta_src["transform"], src_crs=meta_src["crs"],
            dst_transform=meta_dst["transform"], dst_crs=meta_dst["crs"],
            resampling=Resampling.nearest if vecino_mas_cercano else Resampling.bilinear,
            src_nodata=nodata, dst_nodata=nodata,
        )
        return dst
    interp = cv2.INTER_NEAREST if vecino_mas_cercano else cv2.INTER_LINEAR
    if arr2d.dtype == np.float64:
        arr2d = arr2d.astype(np.float32)
    return cv2.resize(arr2d, (ancho, alto), interpolation=interp)


# ---------------------------------------------------------------------------
# Bandas -> DN
# ---------------------------------------------------------------------------

def detectar_escala(stack, validos, dtype_original):
    """Decide cómo convertir a DN (reflectancia*10000) a partir del tipo y del percentil 99."""
    muestra = stack[:, validos] if validos is not None and validos.any() else stack.reshape(stack.shape[0], -1)
    muestra = muestra.reshape(-1)
    if muestra.size > 2_000_000:
        muestra = muestra[:: muestra.size // 2_000_000 + 1]
    muestra = muestra[np.isfinite(muestra)]
    p99 = float(np.percentile(muestra, 99)) if muestra.size else 0.0
    kind = np.dtype(dtype_original).kind
    if kind == "f":
        return ("reflectancia" if p99 <= 3.0 else "dn"), p99
    if np.dtype(dtype_original) == np.uint8:
        return "8bit", p99
    return ("16bit_completo" if p99 > 20000 else "dn"), p99


def leer_stack_bandas(rutas_bandas, escala="auto", orden=BAND_ORDER):
    """
    Lee las bandas de 'orden', las alinea a la rejilla de la primera (B04, 10 m) y las
    convierte a DN (float32). Bandas de 20 m (B8A, B11, B12) se remuestrean bilinealmente.

    Devuelve (dn (C,H,W) float32, meta_referencia, nodata (H,W) bool, info dict)
    """
    faltan = [b for b in orden if b not in rutas_bandas]
    if faltan:
        raise ValueError(f"Faltan bandas: {faltan}")

    ref_arr, ref_meta = leer_raster(rutas_bandas[orden[0]])
    forma = ref_arr.shape[1:]
    dtype_original = ref_arr.dtype
    capas, dtypes, remuestreadas = [], [], []
    for banda in orden:
        if banda == orden[0]:
            arr, meta = ref_arr, ref_meta
        else:
            arr, meta = leer_raster(rutas_bandas[banda])
        dtypes.append(str(arr.dtype))
        capa = arr[0].astype(np.float32)
        if not _mismo_grid(meta, arr.shape[1:], ref_meta, forma):
            capa = remuestrear(capa, meta, forma, ref_meta, vecino_mas_cercano=False,
                               nodata=meta.get("nodata"))
            remuestreadas.append(banda)
        capas.append(capa)
    stack = np.stack(capas, axis=0)

    no_finito = ~np.isfinite(stack).all(axis=0)
    stack[:, no_finito] = 0
    nodata = (stack == 0).all(axis=0) | no_finito
    if ref_meta.get("nodata") is not None:
        nodata |= (stack == ref_meta["nodata"]).all(axis=0)

    if escala == "auto":
        modo, p99 = detectar_escala(stack, ~nodata, dtype_original)
    else:
        if escala not in ESCALAS:
            raise ValueError(f"Escala desconocida: {escala}")
        modo, p99 = escala, None
    dn = stack * ESCALAS[modo]
    dn[:, nodata] = 0

    info = {
        "modo_escala": modo,
        "p99_original": p99,
        "dtypes": dtypes,
        "bandas_remuestreadas": remuestreadas,
        "p99_dn": [float(np.percentile(dn[i][~nodata], 99)) if (~nodata).any() else 0.0
                   for i in range(dn.shape[0])],
    }
    if len(set(dtypes)) > 1:
        info["aviso"] = f"Tipos de dato distintos entre bandas: {dtypes}"
    return dn.astype(np.float32), ref_meta, nodata, info


def leer_tiff_bandas(ruta, n_bandas=4, escala="auto"):
    """Lee un TIFF ya apilado (primeras n_bandas, en el orden en que se guardó) y lo convierte a DN."""
    arr, meta = leer_raster(ruta)
    if arr.shape[0] < n_bandas:
        raise ValueError(f"{ruta} tiene {arr.shape[0]} bandas, se esperaban {n_bandas}")
    stack = arr[:n_bandas].astype(np.float32)
    no_finito = ~np.isfinite(stack).all(axis=0)
    stack[:, no_finito] = 0
    nodata = (stack == 0).all(axis=0) | no_finito
    if escala == "auto":
        modo, p99 = detectar_escala(stack, ~nodata, arr.dtype)
    else:
        if escala not in ESCALAS:
            raise ValueError(f"Escala desconocida: {escala}")
        modo, p99 = escala, None
    dn = stack * ESCALAS[modo]
    dn[:, nodata] = 0
    info = {"modo_escala": modo, "p99_original": p99}
    aviso = aviso_tiff_estirado(stack, nodata, arr.dtype, modo)
    if aviso:
        info["aviso"] = aviso
    return dn.astype(np.float32), meta, nodata, info


def aviso_tiff_estirado(stack, nodata, dtype, modo):
    """
    Detecta TIFF hechos con el generador VIEJO (gdal_translate -scale min max 0 65535 por banda):
    cada banda llega exactamente a 65535 (y casi a 0). Esos valores ya no son DN: el brillo y las
    razones entre bandas (NDVI, BAI) quedan alterados y el modelo marca quemado donde no lo hay.
    No se puede deshacer; hay que regenerar la entrada desde el zip (preparar_inferencias.py).
    """
    if np.dtype(dtype) != np.uint16 or not (~nodata).any():
        return ""
    v = stack[:, ~nodata]
    maximos = v.max(axis=1)
    if (maximos >= 65000).all():
        return ("TIFF estirado por banda a 0-65535 (generador viejo): los valores NO son DN. Solo es válido con un "
                "modelo entrenado con recortes estirados igual (p. ej. Mobile-UNet_1); con un modelo entrenado en DN "
                "regenera la entrada desde el zip con preparar_inferencias.py")
    if modo == "16bit_completo":
        return ("valores uint16 con p99 > 20000: se asumió 0-65535 = reflectancia 0-1. Verifica cómo se "
                "generó este TIFF (si fue estirado por banda, regenéralo con preparar_inferencias.py)")
    return ""


# Medianas plausibles de Sentinel-2 L2A en DN (reflectancia*10000) sobre una escena completa.
# Fuera de estos rangos casi seguro la escala se detectó mal (p. ej. un TIFF de 16 bits que codifica
# reflectancia 0-1 como 0-65535 pero es oscuro y pasó como "dn", o un TIFF estirado por banda).
RANGO_MEDIANA_DN = {"visible": (30, 5000), "nir": (300, 9000)}


def verificar_escala_dn(dn, orden, nodata=None):
    """Devuelve "" si las medianas por banda son plausibles para DN de Sentinel-2, o el motivo si no."""
    if nodata is None:
        nodata = (dn == 0).all(axis=0)
    if not (~nodata).any():
        return "sin píxeles válidos"
    problemas = []
    for i, banda in enumerate(orden):
        tipo = "nir" if banda in ("B08", "B8A") else "visible" if banda in ("B02", "B03", "B04") else None
        if tipo is None:
            continue
        med = float(np.median(dn[i][~nodata][::7]))
        lo, hi = RANGO_MEDIANA_DN[tipo]
        if not lo <= med <= hi:
            problemas.append(f"{banda} mediana {med:.0f} fuera de [{lo}, {hi}]")
    return "; ".join(problemas)


def huella_zip(ruta_zip, banda="B04", tmp_dir=None):
    """(oeste, sur, este, norte) en WGS84 de un zip de EO Browser, leyendo solo una banda. None si no se puede."""
    import tempfile
    if not HAS_RASTERIO:
        return None
    with zipfile.ZipFile(ruta_zip) as zf:
        nombres = [n for n in zf.namelist() if not n.endswith("/")]
        cls = clasificar_rutas(nombres, bandas=(banda,))
        miembro = cls["bandas"].get(banda) or cls["mascara"]
        if miembro is None:
            return None
        with tempfile.TemporaryDirectory(prefix="wf_huella_", dir=tmp_dir) as tmp:
            destino = os.path.join(tmp, "banda" + os.path.splitext(miembro)[1].lower())
            with zf.open(miembro) as src, open(destino, "wb") as dst:
                shutil.copyfileobj(src, dst)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NotGeoreferencedWarning)
                with rasterio.open(destino) as s:
                    if s.crs is None:
                        return None
                    meta = {"georef": True, "transform": s.transform, "crs": s.crs}
                    return bounds_wgs84(meta, s.height, s.width)


def huella_contenido_zip(ruta_zip, banda="B04"):
    """(CRC, tamaño) del archivo de la banda dentro del zip: identifica el mismo producto aunque el zip
    tenga otro nombre. None si no se encuentra la banda."""
    with zipfile.ZipFile(ruta_zip) as zf:
        infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}
        miembro = clasificar_rutas(list(infos), bandas=(banda,))["bandas"].get(banda)
        if miembro is None:
            return None
        return infos[miembro].CRC, infos[miembro].file_size


def cajas_se_intersectan(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def leer_tiff_4bandas(ruta, escala="auto"):
    """Compatibilidad: TIFF R,G,B,NIR."""
    return leer_tiff_bandas(ruta, 4, escala)


def a_uint16(dn):
    return np.clip(np.rint(dn), 0, 65535).astype(np.uint16)


# ---------------------------------------------------------------------------
# Máscara de área quemada (capa Burned Area Detection de EO Browser)
# ---------------------------------------------------------------------------

def _a_unidad(banda, dtype):
    """Escala FIJA a [0,1] según el tipo (nunca min/max por escena)."""
    b = banda.astype(np.float32)
    if dtype == np.uint8:
        return b / 255.0
    if dtype == np.uint16:
        return b / 65535.0
    if np.dtype(dtype).kind == "f":
        return np.nan_to_num(b, nan=0.0)
    return b / float(np.iinfo(dtype).max)


def extraer_mascara_quemado(ruta, forma_ref=None, meta_ref=None, umbral_rojo=0.75, umbral_gb=0.2):
    """
    El script de Sentinel Hub pinta lo quemado como rojo puro [1,0,0] y el resto en
    color verdadero con ganancia 2.5. Un píxel natural con R>=0.75 y G,B<=0.2 exigiría
    B04 >= 5 veces B03, lo que prácticamente no ocurre, así que el criterio es seguro y
    tolera compresión JPG/PNG.

    Devuelve (mascara uint8 0/1/255, info dict)
    """
    arr, meta = leer_raster(ruta)
    dtype = arr.dtype
    info = {"canales": int(arr.shape[0]), "dtype": str(dtype), "alpha": False, "remuestreada": False}

    if arr.shape[0] >= 3:
        r = _a_unidad(arr[0], dtype)
        g = _a_unidad(arr[1], dtype)
        b = _a_unidad(arr[2], dtype)
        quemado = (r >= umbral_rojo) & (g <= umbral_gb) & (b <= umbral_gb)
        validos = np.ones(quemado.shape, dtype=bool)
        idx_alpha = meta.get("alpha")
        if idx_alpha is None and arr.shape[0] == 4:
            idx_alpha = 3  # EO Browser exporta dataMask como 4.a banda
        if idx_alpha is not None and idx_alpha < arr.shape[0]:
            validos = _a_unidad(arr[idx_alpha], dtype) > 0.5
            info["alpha"] = True
    else:
        m = arr[0]
        unicos = set(np.unique(m).tolist())
        # formato del proyecto 0/1/255 (también sin ningún 1 si el archivo declara nodata=255: antes una
        # escena sin quemado con zonas sin dato se leía como binaria 0/X y el "sin dato" contaba como quemado)
        if unicos <= {0, 1, IGNORE_INDEX} and (1 in unicos or meta.get("nodata") == IGNORE_INDEX):
            quemado, validos = m == 1, m != IGNORE_INDEX
        elif len(unicos) <= 2:                               # binaria 0/X
            quemado, validos = m > 0, np.ones(m.shape, dtype=bool)
        else:
            raise ValueError(f"Máscara de {arr.shape[0]} banda(s) con {len(unicos)} valores distintos; "
                             "se esperaba RGB(A) o binaria")

    mascara = quemado.astype(np.uint8)
    mascara[~validos] = IGNORE_INDEX

    if forma_ref is not None and meta_ref is not None and not _mismo_grid(meta, mascara.shape, meta_ref, forma_ref):
        mascara = remuestrear(mascara, meta, forma_ref, meta_ref, vecino_mas_cercano=True, nodata=IGNORE_INDEX)
        info["remuestreada"] = True

    v = mascara != IGNORE_INDEX
    info["fraccion_quemada"] = float((mascara == 1).sum() / max(v.sum(), 1))
    info["pixeles_quemados"] = int((mascara == 1).sum())
    return mascara, info


def cargar_mascara_entrenamiento(ruta):
    """
    Máscara para entrenar/evaluar -> uint8 (H,W) con 0/1/255.
      * 1 banda: formato nuevo (0, 1, 255=ignorar)
      * 3-4 bandas: formato antiguo (rojo > 127 = incendio)
    """
    arr, _ = leer_raster(ruta)
    if arr.shape[0] == 1:
        m = arr[0]
        if m.dtype != np.uint8:
            m = np.clip(m, 0, 255).astype(np.uint8)
        return m
    rojo = arr[0]
    if rojo.dtype == np.uint16:
        rojo = (rojo // 257).astype(np.uint8)
    elif rojo.dtype.kind == "f":
        rojo = (np.clip(rojo, 0, 1) * 255).astype(np.uint8)
    return (rojo > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Normalización de entrada al modelo
# ---------------------------------------------------------------------------

def normalizar(dn, norm):
    """dn (C,H,W) float32 en DN -> entrada del modelo. 'norm' viaja dentro del checkpoint."""
    tipo = norm.get("tipo", "div")
    if tipo == "div":
        return np.clip(dn / float(norm.get("valor", 12500.0)), 0.0, 1.0).astype(np.float32)
    if tipo == "zscore":
        media = np.asarray(norm["media"], dtype=np.float32)[:, None, None]
        desv = np.asarray(norm["desv"], dtype=np.float32)[:, None, None]
        return ((dn - media) / np.maximum(desv, 1e-6)).astype(np.float32)
    raise ValueError(f"Normalización desconocida: {tipo}")


# ---------------------------------------------------------------------------
# Índices espectrales (canales extra calculados al vuelo)
# ---------------------------------------------------------------------------
# Todos reciben reflectancia (DN / 10000). Salen acotados y centrados cerca de 0 para que
# convivan con las bandas normalizadas y quepan en punto fijo sin reescalar.

def _dif_normalizada(a, b):
    """(a - b) / (a + b) en [-1, 1]; 0 donde a + b ~ 0 (sin dato)."""
    suma = a + b
    out = np.zeros_like(a, dtype=np.float32)
    np.divide(a - b, suma, out=out, where=np.abs(suma) > 1e-6)
    return np.clip(out, -1.0, 1.0)


def _bai(b):
    """Burned Area Index (Chuvieco 2002): 1 / ((0.1 - R)^2 + (0.06 - NIR)^2).
    Valores de 0 a ~1e4+; se comprime con log10 y se lleva a ~[0, 1].
    Usa constantes de reflectancia absolutas: es sensible a la calibración del sensor."""
    d = (0.1 - b["B04"]) ** 2 + (0.06 - b["B08"]) ** 2
    bai = 1.0 / np.maximum(d, 1e-6)
    return np.clip(np.log10(1.0 + bai) / 4.0, 0.0, 1.0).astype(np.float32)


def _savi(b, l=0.5):
    n, r = b["B08"], b["B04"]
    return np.clip((1.0 + l) * (n - r) / (n + r + l), -1.5, 1.5).astype(np.float32)


# nombre -> (bandas que necesita, función, descripción)
INDICES_DISPONIBLES = {
    # --- Solo R, G, B, NIR (compatibles con una cámara RGB+IR) ---
    "NDVI":  (("B08", "B04"), lambda b: _dif_normalizada(b["B08"], b["B04"]), "vegetación (NIR-R)/(NIR+R)"),
    "GNDVI": (("B08", "B03"), lambda b: _dif_normalizada(b["B08"], b["B03"]), "vegetación con verde"),
    "SAVI":  (("B08", "B04"), _savi, "NDVI corregido por suelo"),
    "BAI":   (("B04", "B08"), _bai, "área quemada con R y NIR"),
    # --- Requieren SWIR (B11/B12): NO disponibles en la cámara RGB+IR ---
    "NBR":   (("B08", "B12"), lambda b: _dif_normalizada(b["B08"], b["B12"]), "área quemada (estándar)"),
    "NBR2":  (("B11", "B12"), lambda b: _dif_normalizada(b["B11"], b["B12"]), "quemado / humedad"),
    "NDMI":  (("B08", "B11"), lambda b: _dif_normalizada(b["B08"], b["B11"]), "humedad de vegetación"),
}


def bandas_requeridas(bandas_modelo, indices=()):
    """Bandas a leer: las del modelo y, al final, las que solo se usan para índices."""
    salida = list(bandas_modelo)
    for nombre in indices:
        if nombre not in INDICES_DISPONIBLES:
            raise ValueError(f"Índice desconocido: {nombre}. Disponibles: {list(INDICES_DISPONIBLES)}")
        for banda in INDICES_DISPONIBLES[nombre][0]:
            if banda not in salida:
                salida.append(banda)
    return tuple(salida)


def nombres_canales(bandas_modelo, indices=()):
    return list(bandas_modelo) + list(indices)


def calcular_indices(dn, orden, indices, nodata=None):
    """dn (C,H,W) en DN con bandas en 'orden' -> (len(indices),H,W) float32."""
    if not indices:
        return np.zeros((0,) + dn.shape[1:], np.float32)
    if nodata is None:
        nodata = (dn == 0).all(axis=0)
    refl = {}
    canales = []
    for nombre in indices:
        bandas, fn, _ = INDICES_DISPONIBLES[nombre]
        for banda in bandas:
            if banda not in refl:
                if banda not in orden:
                    raise ValueError(f"{nombre} necesita {banda}, que no está en {list(orden)}")
                refl[banda] = dn[orden.index(banda)].astype(np.float32) / 10000.0
        c = fn(refl).astype(np.float32)
        c[nodata] = 0.0
        canales.append(c)
    return np.stack(canales, axis=0)


def construir_entrada(dn, orden, bandas_modelo, indices, norm, nodata=None):
    """
    Entrada del modelo = bandas normalizadas (en el orden de 'bandas_modelo') + índices.
    dn: (C,H,W) DN con bandas en 'orden' (puede traer bandas extra que no se usan).
    Es la ÚNICA función que debe usarse para preparar la entrada (train, val y predicción).
    """
    orden = list(orden)
    faltan = [b for b in bandas_modelo if b not in orden]
    if faltan:
        raise ValueError(f"Faltan bandas {faltan} en {orden}")
    sel = dn[[orden.index(b) for b in bandas_modelo]]
    x = normalizar(sel, norm)
    if not indices:
        return x
    return np.concatenate([x, calcular_indices(dn, orden, indices, nodata)], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Teselado
# ---------------------------------------------------------------------------

def inicios_ventanas(longitud, tam, paso):
    """Posiciones de inicio que cubren [0, longitud) con ventanas de 'tam' y paso 'paso'."""
    if longitud <= tam:
        return [0]
    paso = max(1, int(paso))
    inicios = list(range(0, longitud - tam + 1, paso))
    if inicios[-1] != longitud - tam:
        inicios.append(longitud - tam)
    return inicios


def clasificar_ventanas(mascara, real, tam, traslape, min_fire, max_nodata):
    """
    Recorre la máscara (0/1/255) con ventanas de 'tam' y paso tam-traslape.
    'real' marca los píxeles que existen (False en el relleno de escenas chicas).

    Devuelve (positivos, negativos, bajos, n_descartadas_nodata); cada ventana es
    (y, x, quemados, n_validos, fraccion_quemada, fraccion_nodata, tipo).
    """
    hp, wp = mascara.shape
    paso = max(1, tam - traslape)
    positivos, negativos, bajos = [], [], []
    n_nodata = 0
    for y in inicios_ventanas(hp, tam, paso):
        for x in inicios_ventanas(wp, tam, paso):
            m = mascara[y:y + tam, x:x + tam]
            n_real = int(real[y:y + tam, x:x + tam].sum())
            if n_real == 0:
                continue
            n_validos = int((m != IGNORE_INDEX).sum())
            frac_nodata = 1.0 - n_validos / n_real
            if frac_nodata > max_nodata or n_validos == 0:
                n_nodata += 1
                continue
            quemados = int((m == 1).sum())
            frac = quemados / n_validos
            if frac >= min_fire:
                positivos.append((y, x, quemados, n_validos, frac, frac_nodata, "positivo"))
            elif quemados == 0:
                negativos.append((y, x, quemados, n_validos, frac, frac_nodata, "negativo"))
            else:
                bajos.append((y, x, quemados, n_validos, frac, frac_nodata, "bajo"))
    return positivos, negativos, bajos, n_nodata


def agrupar_por_footprint(cajas):
    """
    Union-find: elementos cuyas cajas (oeste, sur, este, norte) se intersectan forman un sitio.
    cajas: {id: caja o None}. Los que no tienen caja quedan solos. Devuelve {id: id_raiz}.
    """
    padre = {i: i for i in cajas}

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    lista = [(i, c) for i, c in cajas.items() if c is not None]
    for a in range(len(lista)):
        ia, (w1, s1, e1, n1) = lista[a]
        for b in range(a + 1, len(lista)):
            ib, (w2, s2, e2, n2) = lista[b]
            if w1 < e2 and w2 < e1 and s1 < n2 and s2 < n1:
                ra, rb = raiz(ia), raiz(ib)
                if ra != rb:
                    padre[ra] = rb
    return {i: raiz(i) for i in cajas}


def ventana_ponderacion(tam, sigma_rel=0.25, minimo=1e-3):
    """Ventana gaussiana 2D: el centro del parche pesa más que los bordes."""
    c = (tam - 1) / 2.0
    eje = np.arange(tam, dtype=np.float32) - c
    g = np.exp(-(eje ** 2) / (2 * (sigma_rel * tam) ** 2))
    w = np.outer(g, g)
    w /= w.max()
    return np.maximum(w, minimo).astype(np.float32)


def predecir_ventanas(imagen, fn_inferencia, tam=128, traslape=64, lote=16,
                      ponderar=True, progreso=None):
    """
    Predicción por ventanas deslizantes sobre una imagen completa.

    imagen: (C,H,W) float32 ya normalizada
    fn_inferencia: recibe (N,C,tam,tam) float32 y devuelve (N,tam,tam) prob. de incendio
    Devuelve prob (H,W) float32.
    """
    c, alto, ancho = imagen.shape
    pad_h, pad_w = max(0, tam - alto), max(0, tam - ancho)
    if pad_h or pad_w:
        modo = "reflect" if (pad_h < alto and pad_w < ancho) else "edge"
        imagen = np.pad(imagen, ((0, 0), (0, pad_h), (0, pad_w)), mode=modo)
    _, hp, wp = imagen.shape

    paso = max(1, tam - traslape)
    posiciones = [(y, x) for y in inicios_ventanas(hp, tam, paso) for x in inicios_ventanas(wp, tam, paso)]
    peso = ventana_ponderacion(tam) if ponderar else np.ones((tam, tam), np.float32)
    acum = np.zeros((hp, wp), np.float32)
    suma_pesos = np.zeros((hp, wp), np.float32)

    total = len(posiciones)
    for i0 in range(0, total, lote):
        bloque = posiciones[i0:i0 + lote]
        batch = np.stack([imagen[:, y:y + tam, x:x + tam] for y, x in bloque]).astype(np.float32)
        probs = fn_inferencia(batch)
        for (y, x), p in zip(bloque, probs):
            acum[y:y + tam, x:x + tam] += p * peso
            suma_pesos[y:y + tam, x:x + tam] += peso
        if progreso is not None:
            progreso(min(i0 + lote, total), total)

    prob = acum / np.maximum(suma_pesos, 1e-8)
    return prob[:alto, :ancho]


# ---------------------------------------------------------------------------
# Métricas (acumuladas sobre todo el conjunto, no promedio por imagen)
# ---------------------------------------------------------------------------

def conteos_confusion(pred, objetivo):
    """pred bool (H,W); objetivo uint8 0/1/255. Devuelve (tp, fp, fn, tn)."""
    validos = objetivo != IGNORE_INDEX
    t = objetivo == 1
    p = pred.astype(bool)
    tp = int((p & t & validos).sum())
    fp = int((p & ~t & validos).sum())
    fn = int((~p & t & validos).sum())
    tn = int((~p & ~t & validos).sum())
    return tp, fp, fn, tn


def metricas(tp, fp, fn, tn=0):
    def div(a, b):
        return a / b if b > 0 else float("nan")
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "iou": div(tp, tp + fp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "precision": precision,
        "recall": recall,
        "exactitud": div(tp + tn, tp + fp + fn + tn),
    }


def fmt(v, dec=4):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{dec}f}"
