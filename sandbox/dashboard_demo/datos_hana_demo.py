"""
datos_hana_demo.py - Reemplazo de src/dashboard/datos_hana.py para el MODO DEMO (sin SAP HANA).

Expone las mismas funciones que el dashboard importa de datos_hana (leer, leer_postmortems, _conn,
ping_hana_rapido, reiniciar_conexion, _parse_json_safe), pero lee las tablas de los archivos .parquet de
la carpeta datos/ (los crea generar_datos_demo.py). app_demo.py lo registra como "datos_hana" antes de
cargar el dashboard real, así que dashboard.py y health.py no se modifican.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATOS = Path(__file__).resolve().parent / "datos"
LOGS_DEMO = {"LOGS_2026_10": 3_748_811}          # tabla de logs que "procesó" la demo y sus registros
T0, T_MAX = pd.Timestamp("2026-10-01 00:00:00"), pd.Timestamp("2026-10-12 00:00:00")

_POSTMORTEM_COLS = [
    "POSTMORTEM_ID", "EVENTO_ID", "STREAM", "SOURCE_TABLE", "TIPO_ATAQUE",
    "MITRE_TACTIC", "SEVERIDAD_SCORE", "INICIO", "FIN", "APLICACIONES_AFECTADAS",
    "IPS_INVOLUCRADAS", "RESUMEN_EJECUTIVO", "REPORTE_MARKDOWN", "METADATA_JSON",
    "FECHA_GENERACION",
]


class SinHanaEnDemo(RuntimeError):
    """Consulta que en la demo no tiene datos guardados (por ejemplo, el entrenamiento en vivo)."""


def _tablas():
    return sorted(p.stem for p in DATOS.glob("RESULT_*.parquet"))


class _Resultado:
    def __init__(self, df):
        self._df = df

    def collect(self):
        return self._df.copy()


class _ConexionDemo:
    """Responde las pocas consultas de catálogo que hace el dashboard; el resto avisa que es una demo."""

    def sql(self, q):
        qu = " ".join(str(q).upper().split())
        if "RESULT_EVENTS_%" in qu:
            return _Resultado(pd.DataFrame({"TABLE_NAME": [t for t in _tablas() if t.startswith("RESULT_EVENTS_")]}))
        if "FROM TABLES T" in qu:          # inventario del health check y del entrenamiento en vivo
            ahora = pd.Timestamp.now().floor("min")
            filas = [{"TABLE_NAME": t, "RECORD_COUNT": n, "CREATE_TIME": T_MAX} for t, n in LOGS_DEMO.items()]
            filas += [{"TABLE_NAME": t, "RECORD_COUNT": len(pd.read_parquet(DATOS / f"{t}.parquet")),
                       "CREATE_TIME": ahora - pd.Timedelta(hours=2)} for t in _tablas()]
            return _Resultado(pd.DataFrame(filas).sort_values("TABLE_NAME", ignore_index=True))
        if "M_DATABASE" in qu:
            return _Resultado(pd.DataFrame({"VERSION": ["Modo demo · datos de ejemplo (sin conexión a SAP HANA)"]}))
        if "MIN(" in qu and "MAX(" in qu and "LOGS_" in qu:     # rango de semanas de una tabla de logs
            return _Resultado(pd.DataFrame({"T0": [T0], "TMAX": [T_MAX]}))
        raise SinHanaEnDemo("Modo demo: esta acción necesita SAP HANA Cloud, que no está conectada.")


_CONEXION = _ConexionDemo()


def _conn():
    return _CONEXION


@st.cache_data(ttl=15, show_spinner=False)
def ping_hana_rapido():
    """En la demo no hay HANA que sondear: se reporta una respuesta inmediata."""
    return 1.0


def reiniciar_conexion():
    ping_hana_rapido.clear()


@st.cache_data(ttl=600, show_spinner="Cargando datos…")
def leer(tipo, mes):
    df = pd.read_parquet(DATOS / f"RESULT_{tipo}_{mes}.parquet")
    for c in ("WEEK_START", "WEEK_END", "WINDOW_START", "INICIO", "FIN", "VENTANA_PICO"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _parse_json_safe(raw):
    """Convierte METADATA_JSON a dict de forma segura (igual que en datos_hana.py)."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


@st.cache_data(ttl=120, show_spinner="Cargando reportes postmortem…")
def leer_postmortems(mes):
    ruta = DATOS / f"RESULT_POSTMORTEMS_{mes}.parquet"
    if not ruta.exists():
        return pd.DataFrame(columns=_POSTMORTEM_COLS)
    df = pd.read_parquet(ruta)
    for c in ("INICIO", "FIN", "FECHA_GENERACION"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.sort_values(["SEVERIDAD_SCORE", "FECHA_GENERACION"], ascending=[False, False], ignore_index=True)
