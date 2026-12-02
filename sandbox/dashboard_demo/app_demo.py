"""
app_demo.py - Lanza el dashboard REAL de Forestia en modo demo, sin SAP HANA.

Registra datos_hana_demo como el módulo "datos_hana" y después ejecuta src/dashboard/dashboard.py tal
cual. Así todas las páginas, gráficas, PDF y textos son los del dashboard de producción; solo cambia de
dónde salen los datos (archivos .parquet en datos/ en lugar de las tablas RESULT_* de HANA).

Uso (desde la raíz del repo):
    streamlit run sandbox/dashboard_demo/app_demo.py
"""
import runpy
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO = DEMO_DIR.parents[1]
DASHBOARD = REPO / "src" / "dashboard" / "dashboard.py"
for p in (DEMO_DIR, REPO / "src" / "dashboard", REPO / "src", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if not (DEMO_DIR / "datos" / "RESULT_EVENTS_2026_10.parquet").exists():
    raise SystemExit("Faltan los datos de la demo. Corre primero: python sandbox/dashboard_demo/generar_datos_demo.py")

import datos_hana_demo  # noqa: E402

sys.modules["datos_hana"] = datos_hana_demo      # el dashboard y health.py leerán de los archivos de la demo

# --- Health Check: en la demo solo se muestran los indicadores y las verificaciones ------------------
# Las gráficas de abajo (tasa de anomalías, volumen de logs, inventario de tablas) se quitan aquí, sin tocar
# src/dashboard/health.py. vista_health dibuja cada sección con la función tarjeta(...) que le pasa el
# dashboard; se envuelve para que, al pedir una tarjeta distinta de "Verificaciones del sistema", corte ahí.
import health  # noqa: E402

TARJETAS_DEMO = {"Verificaciones del sistema", "System checks"}
_vista_health_original = getattr(health, "_vista_health_original", health.vista_health)
health._vista_health_original = _vista_health_original     # Streamlit reejecuta este archivo: no envolver dos veces


class _FinHealthDemo(Exception):
    """Señal interna para dejar de dibujar el Health Check después de las verificaciones."""


def _vista_health_demo(tarjeta, estilo, mostrar, hana_error=None):
    def tarjeta_demo(titulo, *args, **kwargs):
        if titulo not in TARJETAS_DEMO:
            raise _FinHealthDemo
        return tarjeta(titulo, *args, **kwargs)
    try:
        _vista_health_original(tarjeta_demo, estilo, mostrar, hana_error=hana_error)
    except _FinHealthDemo:
        pass


health.vista_health = _vista_health_demo    # dashboard.py hace "from health import vista_health" en cada recarga

runpy.run_path(str(DASHBOARD), run_name="__main__")

# Aviso al final de la barra lateral: deja claro que son datos de ejemplo.
import streamlit as st  # noqa: E402

with st.sidebar:
    es = st.session_state.get("idioma", "es") != "en"
    st.caption("🧪 " + ("**Modo demo:** datos de ejemplo de octubre de 2026. No hay conexión a SAP HANA."
                       if es else
                       "**Demo mode:** sample data from October 2026. Not connected to SAP HANA."))
