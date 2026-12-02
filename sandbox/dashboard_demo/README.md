# Dashboard de Forestia en modo demo (sin SAP HANA)

Versión del dashboard para **presentar mientras SAP HANA Cloud no está disponible**. Es el dashboard
real (`src/dashboard/dashboard.py`, sin modificarlo), pero lee las tablas de resultados de archivos de
ejemplo en lugar de HANA.

## Cómo correrlo

Desde la raíz del repositorio, en dos terminales:

```bash
node src/chatbot/server.js
```

```bash
streamlit run sandbox/dashboard_demo/app_demo.py
```

Abre la dirección que muestra Streamlit (normalmente `http://localhost:8501`). La primera terminal es
el servidor de Sapy; si no lo levantas, todo funciona menos el chat.

Si faltan los datos (carpeta `datos/` vacía), créalos una vez:

```bash
python sandbox/dashboard_demo/generar_datos_demo.py
```

## Qué funciona

| Funciona | No funciona en la demo |
| --- | --- |
| Las seis páginas: Resumen, Eventos, Tipos de ataque, Postmortems SOC, Metodología y MLOps | Envío por correo, si no está configurado Resend en `.env` (igual que sin la demo) |
| Español e inglés, filtros de origen, intervalo y zoom en la gráfica | |
| 8 postmortems con descarga en PDF y Markdown | |
| Health checks (dicen "Modo demo" en la versión de HANA) | |
| Sapy, con el servidor de Node levantado | |

En el Health Check de MLOps, la demo muestra solo los indicadores y las verificaciones: las gráficas de
abajo (tasa de anomalías, volumen de logs e inventario de tablas) se ocultan desde `app_demo.py`, sin
modificar `src/dashboard/health.py`. Para volver a mostrarlas, quita de `app_demo.py` el bloque marcado
como "Health Check".

La demo usa el `src/dashboard/dashboard.py` que tengas en tu copia local. El entrenamiento en vivo de
MLOps ya se quitó del dashboard (commit `11898ee` de Carolina); si tu copia todavía lo tiene, esa vista
no funciona en la demo porque necesita HANA.

En la barra lateral aparece el aviso **"Modo demo: datos de ejemplo de octubre de 2026"**.

## De dónde salen los datos

`generar_datos_demo.py` crea datos **sintéticos** de octubre de 2026 que reproducen los resultados del
CRISP:

- Mismo número de ventanas que la corrida real (6,334 a 5 min, 2,110 a 15 min, etc.).
- System a 5 min: **65 ventanas anómalas → 14 eventos → 7 relevantes** (4 de Contexto SAP y 3 DDoS),
  en las fechas de la tabla 35 del CRISP. Los demás tamaños siguen las tablas 33 y 36.
- LLM: 0 eventos relevantes, como en la corrida real.

Las ventanas son inventadas, pero los eventos, la relevancia, el tipo de ataque, la consistencia y el
armado de las tablas los calcula **el código real del pipeline** (`src/workflow.py` y `src/helpers/`).
Los postmortems los escribe el agente forense real con su motor determinístico (sin Gemini), con
evidencia de logs inventada. Las IPs son de rangos reservados para documentación (RFC 5737).

Las intensidades (|z|) son aproximadas y los números de evento no coinciden con los del CRISP.

## Archivos

| Archivo | Qué hace |
| --- | --- |
| `app_demo.py` | Lanzador: registra la capa falsa de HANA y ejecuta el dashboard real |
| `datos_hana_demo.py` | Reemplaza `src/dashboard/datos_hana.py`: lee los `.parquet` de `datos/` |
| `generar_datos_demo.py` | Crea los datos de ejemplo en `datos/` |
| `datos/` | Las tablas `RESULT_*_2026_10` en formato parquet (unos 800 KB) |
