"""
generar_datos_demo.py - Datos de ejemplo para el dashboard SIN SAP HANA.

Crea las tablas RESULT_*_2026_10 y RESULT_POSTMORTEMS_2026_10 con el mismo formato que produce el
pipeline de producción, para que el dashboard (src/dashboard/dashboard.py, sin modificarlo) se pueda
presentar mientras HANA no está disponible.

Cómo se arman:
  1. Ventanas SINTÉTICAS de octubre de 2026 (1 al 11 de octubre, dos semanas: 7 y 4 días), con la
     misma cantidad de ventanas que la corrida real (6,334 a 5 min, 2,110 a 15 min...) y valores
     típicos de cada variable tomados del análisis exploratorio.
  2. Se colocan los incidentes de octubre que documenta el CRISP (tabla 35: fechas, número de
     ventanas y variables principales) y anomalías débiles que no llegan a ser relevantes.
  3. Todo lo demás lo calcula el CÓDIGO REAL del pipeline: z-scores, eventos, relevancia, firmas,
     K-means de consistencia (con scikit-learn en lugar de PAL) y el armado de las tablas.
  4. Los postmortems los redacta el agente forense real con su motor determinístico (sin Gemini),
     usando evidencia de logs inventada (IPs de rangos de documentación, RFC 5737).

Los números de ventanas anómalas, eventos y eventos relevantes coinciden con el CRISP; las
intensidades (|z|) son aproximadas porque los datos son sintéticos.

Uso (desde la raíz del repo):
    /opt/miniconda3/bin/python sandbox/dashboard_demo/generar_datos_demo.py
"""
import json
import logging
import os
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO = DEMO_DIR.parents[1]
for p in (REPO / "src" / "dashboard", REPO / "src", REPO):
    sys.path.insert(0, str(p))

# Sin LLM: el agente usa su motor determinístico (load_dotenv no sobreescribe variables ya definidas).
os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from sklearn.cluster import KMeans                   # noqa: E402
from sklearn.ensemble import IsolationForest         # noqa: E402

import workflow as wf                                # noqa: E402
from helpers import clustering, resultados, ventanas # noqa: E402
from helpers.explicacion import zscores              # noqa: E402
from helpers.semanas import tabla_semanas            # noqa: E402
from mcp_hana_tools import HanaMcpTools              # noqa: E402
from agente_forense_postmortem import AgenteForensePostmortem  # noqa: E402

logging.basicConfig(level=logging.WARNING)
SALIDA = DEMO_DIR / "datos"
MES = "2026_10"
TABLA = "LOGS_2026_10"
T0 = pd.Timestamp("2026-10-01 00:00:00")
T_MAX = pd.Timestamp("2026-10-12 00:00:00")          # 11 días: una semana de 7 y otra de 4
SIZES = ventanas.WINDOW_SIZES_S
RNG = np.random.default_rng(42)

# --------------------------------------------------------------------------------------------------
# 1) Valores típicos por variable (media y desviación a 5 min; tomados del análisis exploratorio)
# --------------------------------------------------------------------------------------------------
BASE_SYSTEM = {   # variable: (media a 5 min, desviación a 5 min, escala con el tamaño de ventana)
    "TOTAL_REQUESTS": (700, 30, True), "REQUEST_RATE_STD": (0.65, 0.029, False),
    "UNIQUE_IPS_COUNT": (104.6, 1.7, False), "ERROR_RATE_400": (0.34, 0.03, False),
    "ERROR_RATE_500": (0.17, 0.024, False), "RATIO_ERROR": (0.139, 0.015, False),
    "RATIO_WARN": (0.11, 0.012, False), "RATIO_SECURITY": (0.028, 0.007, False),
    "RATIO_INFO": (0.37, 0.021, False), "RATIO_AUDIT": (0.05, 0.008, False),
    "IP_ENTROPY": (0.98, 0.0027, False), "GET_VS_POST_RATIO": (0.20, 0.017, False),
    "JS_HTTP_STATUS_CODE": (0.020, 0.006, False), "JS_HEADERS_HTTP_REQUEST_METHOD": (0.010, 0.003, False),
    "JS_SAP_FUNCTION_LOG_TYPE": (0.018, 0.005, False), "JS_HEATHERS_REQUEST_PATH": (0.060, 0.012, False),
    "JS_SAP_FUNCTION_APPLICATION": (0.022, 0.006, False), "JS_SAP_SOURCE_TYPE": (0.012, 0.004, False),
    "JS_SAP_APP_ENV": (0.010, 0.003, False), "JS_REGION_CODE": (0.090, 0.015, False),
    "JS_HEADERS_CONTENT_TYPE": (0.008, 0.003, False), "IP_TOP_SHARE": (0.020, 0.003, False),
    "NON_200_RATE": (0.45, 0.02, False), "INTERVAL_CV": (1.0, 0.05, False),
}
ORDEN_SYSTEM = ["TOTAL_REQUESTS", "REQUEST_RATE_STD", "UNIQUE_IPS_COUNT", "ERROR_RATE_400", "ERROR_RATE_500",
                "RATIO_ERROR", "RATIO_WARN", "RATIO_SECURITY", "RATIO_INFO", "RATIO_AUDIT", "IP_ENTROPY",
                "GET_VS_POST_RATIO"] + ["JS_" + c for c in ventanas.CATEGORICAL_COLS_SYSTEM] + \
               ["IP_TOP_SHARE", "NON_200_RATE", "INTERVAL_CV"]

BASE_LLM = {
    "TOTAL_LLM_REQUESTS": (383, 15, True), "AVG_LLM_COST_USD": (0.0124, 0.0005, False),
    "INJECTION_COUNT": (2.0, 1.2, True), "SAFETY_POLICY_COUNT": (3.0, 1.5, True),
    "AUTH_FAILURE_COUNT": (4.0, 1.8, True), "ACCESS_DENIED_COUNT": (2.5, 1.4, True),
    "RATE_ABUSE_COUNT": (5.0, 2.0, True), "DUPLICATE_REQUEST_COUNT": (1.5, 1.0, True),
    "MALFORMED_INPUT_COUNT": (2.0, 1.2, True), "AVG_TOKEN_RATIO": (1.45, 0.10, False),
    "AVG_RESPONSE_TIME_MS": (8770, 450, False), "LLM_ERROR_RATE": (0.20, 0.02, False),
    "LLM_TIMEOUT_RATE": (0.099, 0.016, False), "TEMPERATURE_VARIANCE": (0.187, 0.009, False),
    "PROMPT_CATEGORY_ENTROPY": (0.9746, 0.0076, False), "STREAM_RATIO": (0.50, 0.027, False),
    "AVG_PROMPT_LENGTH": (111.2, 1.0, False), "MAX_PROMPT_LENGTH": (173, 4.0, False),
}
ORDEN_LLM = ["TOTAL_LLM_REQUESTS", "AVG_LLM_COST_USD"] + list(ventanas.LLM_MESSAGE_THEMES) + \
            ["AVG_TOKEN_RATIO", "AVG_RESPONSE_TIME_MS", "LLM_ERROR_RATE", "LLM_TIMEOUT_RATE",
             "TEMPERATURE_VARIANCE", "PROMPT_CATEGORY_ENTROPY", "STREAM_RATIO", "AVG_PROMPT_LENGTH",
             "MAX_PROMPT_LENGTH"]
# En producción la ventana System trae también JS_HEADERS_HTTP_HOST, que no entra al modelo.
BASE_SYSTEM["JS_HEADERS_HTTP_HOST"] = (0.030, 0.008, False)
BASE = {"system": BASE_SYSTEM, "llm": BASE_LLM}
ORDEN = {"system": ORDEN_SYSTEM, "llm": ORDEN_LLM}
assert sorted(set(ORDEN_SYSTEM) - {"JS_HEADERS_HTTP_HOST"}) == sorted(wf.FEATURES_SYSTEM)
assert sorted(ORDEN_LLM) == sorted(wf.FEATURES_LLM)

# --------------------------------------------------------------------------------------------------
# 2) Incidentes de octubre (tabla 35 del CRISP a 5 min; los demás tamaños siguen las tablas 33 y 36)
#    Cada patrón: tres variables con su |z| objetivo y su signo.
# --------------------------------------------------------------------------------------------------
P = {
    "CTX_A": [("IP_TOP_SHARE", 1), ("JS_HTTP_STATUS_CODE", 1), ("JS_SAP_APP_ENV", 1)],
    "CTX_B": [("JS_SAP_FUNCTION_LOG_TYPE", 1), ("JS_SAP_FUNCTION_APPLICATION", 1), ("JS_HEATHERS_REQUEST_PATH", 1)],
    "CTX_C": [("JS_SAP_FUNCTION_APPLICATION", 1), ("IP_TOP_SHARE", 1), ("JS_HTTP_STATUS_CODE", 1)],
    "DDOS_A": [("UNIQUE_IPS_COUNT", 1), ("JS_SAP_FUNCTION_APPLICATION", 1), ("ERROR_RATE_500", 1)],
    "DDOS_B": [("UNIQUE_IPS_COUNT", 1), ("JS_HEATHERS_REQUEST_PATH", 1), ("ERROR_RATE_400", 1)],
    "FB": [("ERROR_RATE_400", 1), ("RATIO_SECURITY", 1), ("INTERVAL_CV", -1)],
}
# (inicio, número de ventanas, patrón, |z| objetivo de las tres variables)
EVENTOS = {
    300: [("2026-10-01 09:30:00", 5, "CTX_C", (8.6, 8.0, 7.5)),
          ("2026-10-01 12:42:30", 7, "CTX_B", (25.2, 14.4, 6.0)),
          ("2026-10-01 23:47:30", 8, "DDOS_A", (24.8, 5.9, 4.3)),
          ("2026-10-05 13:02:30", 14, "CTX_A", (21.8, 11.6, 11.5)),
          ("2026-10-09 09:17:30", 8, "DDOS_B", (15.9, 2.6, 2.4)),
          ("2026-10-09 10:00:00", 9, "DDOS_B", (10.1, 2.4, 2.2)),
          ("2026-10-10 02:40:00", 6, "CTX_A", (26.6, 18.3, 18.0))],
    900: [("2026-10-01 23:45:00", 3, "DDOS_A", (18.0, 5.5, 4.0)),
          ("2026-10-03 03:00:00", 2, "FB", (9.0, 6.0, 5.0)),
          ("2026-10-05 13:00:00", 5, "CTX_A", (17.0, 10.0, 9.0)),
          ("2026-10-08 22:00:00", 4, "FB", (14.0, 9.0, 7.0)),
          ("2026-10-09 09:15:00", 3, "DDOS_B", (13.0, 3.0, 2.5)),
          ("2026-10-09 10:00:00", 3, "DDOS_B", (9.0, 3.0, 2.5)),
          ("2026-10-10 02:37:30", 2, "CTX_A", (16.0, 12.0, 11.0))],
    1800: [("2026-10-01 23:30:00", 2, "DDOS_A", (12.0, 5.0, 4.0)),
           ("2026-10-05 13:00:00", 2, "CTX_A", (12.0, 8.0, 7.0)),
           ("2026-10-08 22:00:00", 2, "FB", (10.0, 7.0, 6.0)),
           ("2026-10-09 09:15:00", 2, "DDOS_B", (9.0, 3.0, 2.5)),
           ("2026-10-10 02:30:00", 2, "CTX_A", (11.0, 8.0, 7.0))],
    3600: [("2026-10-01 12:00:00", 2, "CTX_B", (9.0, 7.0, 5.0)),
           ("2026-10-05 13:00:00", 2, "CTX_A", (9.5, 7.0, 6.0)),
           ("2026-10-08 22:00:00", 2, "FB", (8.0, 6.0, 5.0))],
    10800: [("2026-10-05 12:00:00", 1, "CTX_A", (7.0, 5.5, 5.0)),
            ("2026-10-08 21:00:00", 2, "FB", (6.5, 5.0, 4.5))],
}
# Anomalías débiles (no relevantes): (stream, tamaño) -> (sueltas, en pares)
EXTRAS = {("system", 300): (6, 1), ("system", 1800): (1, 0),
          ("llm", 300): (55, 5), ("llm", 900): (20, 1), ("llm", 1800): (11, 0),
          ("llm", 3600): (6, 0), ("llm", 10800): (3, 0)}


def semanas_rango():
    n = 2
    return tabla_semanas(T0, T_MAX, n, wf.WEEK_DAYS)


def ventanas_semana(w_ini, w_fin, size_s):
    """Inicios de ventana de la semana (paso = mitad del tamaño), sin las parciales del final."""
    paso = pd.Timedelta(seconds=size_s // 2)
    inicios = pd.date_range(w_ini, w_fin - pd.Timedelta(seconds=size_s), freq=paso)
    return inicios


def generar_base(stream, size_s, n):
    """Valores normales con un ligero ciclo diario; el ruido se recorta a ±3.5 desviaciones."""
    f = np.sqrt(300 / size_s)
    datos = {}
    for var, (mu, sd, escala) in BASE[stream].items():
        mu_s = mu * size_s / 300 if escala else mu
        sd_s = sd * size_s / 300 * f if escala else sd * f
        datos[var] = (mu_s, sd_s, np.clip(RNG.standard_normal(n), -3.5, 3.5))
    return datos


def construir_semana(stream, size_s, inicios, eventos, extras):
    """
    DataFrame de ventanas de una semana con valores sintéticos, LABEL y SCORE.
    Las variables de los incidentes se ajustan en varias pasadas para que su |z| (calculado igual que en
    producción, contra todas las ventanas de la semana) se acerque al objetivo.
    """
    n = len(inicios)
    base = generar_base(stream, size_s, n)
    mu = {v: base[v][0] for v in base}
    sd = {v: base[v][1] for v in base}
    z_ruido = {v: base[v][2].copy() for v in base}
    etiqueta = np.ones(n, dtype=int)

    # Ubicar incidentes
    colocados = []
    for ini, nv, patron, zs in eventos:
        i0 = int(np.searchsorted(inicios, pd.Timestamp(ini)))
        idx = np.arange(i0, min(i0 + nv, n))
        perfil = 1.0 - 0.55 * np.abs(np.linspace(-1, 1, len(idx))) if len(idx) > 1 else np.ones(1)
        colocados.append((idx, [(var, sg * z) for (var, sg), z in zip(P[patron], zs)], perfil))
        etiqueta[idx] = -1

    # Anomalías débiles: lejos de los incidentes y entre sí
    ocupado = np.zeros(n, dtype=bool)
    for idx, _, _ in colocados:
        ocupado[max(idx[0] - 6, 0):idx[-1] + 7] = True
    sueltas, pares = extras
    candidatos = [i for i in RNG.permutation(np.arange(3, n - 4))]
    elegidos = []
    for i in candidatos:
        if len(elegidos) >= sueltas + pares:
            break
        if not ocupado[max(i - 6, 0):i + 8].any():
            largo = 2 if len(elegidos) >= sueltas else 1
            elegidos.append(np.arange(i, i + largo))
            ocupado[max(i - 6, 0):i + 8] = True
    variables = list(BASE[stream])
    debiles = []
    for idx in elegidos:
        vs = RNG.choice(variables, size=2, replace=False)
        debiles.append((idx, [(v, float(RNG.uniform(2.8, 4.3)) * RNG.choice([-1, 1])) for v in vs]))
        etiqueta[idx] = -1
    if stream == "llm" and size_s == 300 and debiles:      # el máximo de octubre en LLM: 4.91 en SAFETY_POLICY_COUNT
        debiles[0] = (debiles[0][0], [("SAFETY_POLICY_COUNT", 4.91)])

    # Ajuste iterativo de las desviaciones inyectadas para acercarse al |z| objetivo
    escala = {(k, var): 1.0 for k, (_, objetivos, _) in enumerate(colocados) for var, _ in objetivos}
    escala.update({("d", k, var): 1.0 for k, (_, objs) in enumerate(debiles) for var, _ in objs})
    for _ in range(8):
        z = {v: z_ruido[v].copy() for v in variables}
        for k, (idx, objetivos, perfil) in enumerate(colocados):
            for var, zt in objetivos:
                z[var][idx] = zt * escala[(k, var)] * perfil
        for k, (idx, objs) in enumerate(debiles):
            for var, zt in objs:
                z[var][idx] = zt * escala[("d", k, var)]
        valores = {v: mu[v] + z[v] * sd[v] for v in variables}
        # Ciclo diario del volumen: más tráfico de día (pico a las 15 h) y menos de madrugada
        hora = inicios.hour + inicios.minute / 60
        for v in ("TOTAL_REQUESTS", "TOTAL_LLM_REQUESTS"):
            if v in valores:
                valores[v] = valores[v] + mu[v] * 0.12 * np.sin(2 * np.pi * (hora - 9) / 24)
        df = pd.DataFrame(valores)
        m, s = df.mean(), df.std(ddof=0).replace(0, np.nan)
        for k, (idx, objetivos, _) in enumerate(colocados):
            for var, zt in objetivos:
                real = float(((df.loc[idx, var] - m[var]) / s[var]).abs().max())
                escala[(k, var)] *= min(abs(zt) / max(real, 1e-6), 3.0)
        for k, (idx, objs) in enumerate(debiles):
            for var, zt in objs:
                real = float(((df.loc[idx, var] - m[var]) / s[var]).abs().max())
                escala[("d", k, var)] *= min(abs(zt) / max(real, 1e-6), 3.0)

    # Rangos válidos (proporciones entre 0 y 1, conteos no negativos y enteros)
    for v in variables:
        if v.startswith(("RATIO_", "ERROR_RATE", "NON_200", "JS_", "IP_", "LLM_", "STREAM_", "PROMPT_")):
            df[v] = df[v].clip(0, 1)
        if v.endswith("_COUNT") or v.startswith("TOTAL_") or v == "MAX_PROMPT_LENGTH":
            df[v] = df[v].clip(lower=0).round()
        df[v] = df[v].clip(lower=0)

    df.insert(0, "WINDOW_START", inicios)
    df.insert(0, "WINDOW_INDEX", np.arange(1, n + 1))
    df = df[["WINDOW_INDEX", "WINDOW_START"] + ORDEN[stream]]
    # SCORE como el de PAL: más alto = más anómalo; las ventanas marcadas quedan arriba
    feats = wf.FEATURES[stream]
    iso = IsolationForest(n_estimators=wf_n_estimators(), max_samples=min(256, n), random_state=42)
    score = -iso.fit(df[feats]).score_samples(df[feats])
    corte = np.quantile(score, 0.99)
    score = np.where(etiqueta == -1, np.maximum(score, corte + 0.01 + RNG.uniform(0, 0.05, n)), score)
    df["SCORE"] = score
    df["LABEL"] = etiqueta
    return df


def wf_n_estimators():
    from helpers.IsolationForest import N_ESTIMATORS
    return N_ESTIMATORS


def construir_R(semanas):
    """Mismo formato que ModelIForest: R[tamaño][stream] = {'if': ventanas, 'z': z largos de las anómalas}."""
    R = {s: {st: {"if": [], "z": []} for st in ("system", "llm")} for s in SIZES}
    for sem in semanas.itertuples():
        for s in SIZES:
            inicios = ventanas_semana(sem.WEEK_START, sem.WEEK_END, s)
            for st in ("system", "llm"):
                evs = [e for e in (EVENTOS.get(s, []) if st == "system" else [])
                       if sem.WEEK_START <= pd.Timestamp(e[0]) < sem.WEEK_END]
                ex = EXTRAS.get((st, s), (0, 0))
                # Reparte las anómalas débiles entre las semanas según su número de ventanas
                frac = len(inicios) / sum(len(ventanas_semana(w.WEEK_START, w.WEEK_END, s)) for w in semanas.itertuples())
                ex_sem = (int(round(ex[0] * frac)), int(round(ex[1] * frac))) if sem.WEEK == 0 else \
                         (ex[0] - int(round(ex[0] * (1 - frac))), ex[1] - int(round(ex[1] * (1 - frac))))
                win = construir_semana(st, s, inicios, evs, ex_sem)
                idx = win.loc[win["LABEL"] == -1, "WINDOW_INDEX"].tolist()
                z = zscores(win.drop(columns=["SCORE", "LABEL"]), idx, wf.FEATURES[st])
                for df, nombre in ((win, "if"), (z, "z")):
                    df.insert(0, "WEEK", sem.WEEK)
                    R[s][st][nombre].append(df)
    return {s: {st: {k: pd.concat(v, ignore_index=True) for k, v in R[s][st].items()} for st in R[s]} for s in R}


def kmeans_sklearn(_conn, X, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X.to_numpy()) + 1


def validacion_sklearn(R):
    partes = []
    for s, st, d in wf._iter(R):
        d["mapa"]["CLUSTER_ID"], d["estados"] = clustering.clusterizar_semanas(None, d["X"], d["mapa"],
                                                                                clusterer=kmeans_sklearn)
        partes.append(clustering.validar_semanas(d["mapa"], d["estados"]).assign(tamaño=ventanas.size_label(s), stream=st))
    return pd.concat(partes, ignore_index=True)


# --------------------------------------------------------------------------------------------------
# 3) Postmortems con el agente real (motor determinístico) y evidencia inventada
# --------------------------------------------------------------------------------------------------
APPS = {"DDoS": ["sap-ariba", "sap-s4hana-finance"], "Contexto SAP": ["sap-successfactors", "sap-fiori-launchpad"],
        "Fuerza bruta": ["sap-fiori-launchpad"], "DoS": ["sap-s4hana-finance"]}
EVIDENCIA = {
    "DDoS": ("GET", "/sap/opu/odata/sap/API_SALES_ORDER_SRV", 503, "WARNING",
             "Service unavailable: connection pool exhausted on gateway"),
    "Contexto SAP": ("POST", "/sap/bc/ui5_ui5/sap/hcm_profile", 403, "SECURITY",
                     "Unexpected environment switch: staging client calling production tenant"),
    "Fuerza bruta": ("POST", "/sap/bc/login", 401, "SECURITY",
                     "Logon failed for user ADMIN_SVC: invalid password (attempt from same source)"),
}


class McpDemo(HanaMcpTools):
    """Herramientas del agente sobre los datos de demo, sin HANA."""

    def __init__(self, eventos, ventanas_sys):
        self.conn, self._owns_conn = None, False
        self._eventos, self._win = eventos, ventanas_sys
        self.guardados = []

    def get_candidate_incidents(self, mes, stream=None, top_k=None):
        rel = self._eventos[self._eventos["RELEVANTE"] == 1].sort_values(["SCORE_PICO", "N_VENTANAS"],
                                                                          ascending=False)

        class _R:
            def __init__(self, df): self.df = df
            def collect(self): return self.df

        class _C:
            def sql(self, _q): return _R(rel.copy())

        self.conn = _C()
        return HanaMcpTools.get_candidate_incidents(self, mes, stream, top_k)

    def get_incident_windows_telemetry(self, mes, stream, evento_id, window_size_s=None):
        w = self._win[(self._win["EVENTO_ID"] == evento_id) & (self._win["WINDOW_SIZE_S"] == window_size_s)]
        feats = [c for c in wf.FEATURES["system"] if c in w.columns]
        return {"total_ventanas": len(w),
                "ventanas": [{"window_start": str(r.WINDOW_START), "score": float(r.SCORE), "label": int(r.LABEL)}
                             for r in w.itertuples()],
                "metricas_resumen": {c: {"mean": float(w[c].mean()), "max": float(w[c].max()),
                                         "min": float(w[c].min())} for c in feats}}

    def sample_raw_logs_for_incident(self, source_table, inicio, fin, stream="system", limit=30):
        tipo = self._tipo_actual
        metodo, ruta, codigo, nivel, msg = EVIDENCIA.get(tipo, EVIDENCIA["Contexto SAP"])
        ini = pd.Timestamp(inicio)
        if tipo == "DDoS":
            ips = [f"198.51.100.{10 + i}" for i in range(8)] + [f"203.0.113.{40 + i}" for i in range(7)]
        elif tipo == "Fuerza bruta":
            ips = ["203.0.113.77"]
        else:
            ips = ["192.0.2.44", "192.0.2.45"]
        apps = APPS.get(tipo, ["sap-core-services"])
        filas = [{"TIMESTAMP": str(ini + pd.Timedelta(seconds=37 * i)), "CLIENT_IP": ips[i % len(ips)],
                  "HEADERS_HTTP_REQUEST_METHOD": metodo, "HEATHERS_REQUEST_PATH": ruta, "HTTP_STATUS_CODE": codigo,
                  "SAP_FUNCTION_LOG_TYPE": nivel, "SAP_FUNCTION_APPLICATION": apps[i % len(apps)],
                  "SAP_FUNCTION_MESSAGE": msg} for i in range(min(limit, 40))]
        return {"total_obtenidos": len(filas), "aplicaciones_afectadas": apps,
                "ips_involucradas": ips[:15], "logs_muestra": filas}

    def persist_postmortem_report(self, mes, d):
        self.guardados.append(d)
        return True


def postmortems(tablas):
    ev = tablas[f"RESULT_EVENTS_{MES}"]
    ev_sys = ev[ev["STREAM"] == "system"]
    mcp = McpDemo(ev_sys, tablas[f"RESULT_WINDOWS_SYSTEM_{MES}"])
    agente = AgenteForensePostmortem(mcp_tools=mcp)
    for inc in mcp.get_candidate_incidents(MES):
        mcp._tipo_actual = inc["tipo_ataque"]
        agente.investigar_y_redactar(MES, inc, output_dir=None)
    filas = []
    for i, d in enumerate(mcp.guardados):
        filas.append({
            "POSTMORTEM_ID": d["postmortem_id"], "EVENTO_ID": int(d["evento_id"]), "STREAM": d["stream"],
            "SOURCE_TABLE": d.get("source_table", TABLA), "TIPO_ATAQUE": d["tipo_ataque"],
            "MITRE_TACTIC": d.get("mitre_tactic", "N/A"), "SEVERIDAD_SCORE": float(d.get("severidad_score", 0.0)),
            "INICIO": pd.to_datetime(d["inicio"]), "FIN": pd.to_datetime(d["fin"]),
            "APLICACIONES_AFECTADAS": ", ".join(d.get("aplicaciones_afectadas", [])),
            "IPS_INVOLUCRADAS": ", ".join(d.get("ips_involucradas", [])),
            "RESUMEN_EJECUTIVO": d.get("resumen_ejecutivo", ""), "REPORTE_MARKDOWN": d.get("reporte_markdown", ""),
            "RESUMEN_EJECUTIVO_EN": d.get("resumen_ejecutivo_en"), "REPORTE_MARKDOWN_EN": d.get("reporte_markdown_en"),
            "METADATA_JSON": json.dumps(d.get("metadata_json", {}), ensure_ascii=False, default=str),
            "FECHA_GENERACION": pd.Timestamp("2026-10-12 06:00:00") + pd.Timedelta(minutes=2 * i),
        })
    return pd.DataFrame(filas).sort_values("SEVERIDAD_SCORE", ascending=False).reset_index(drop=True)


def main():
    SALIDA.mkdir(exist_ok=True)
    semanas = semanas_rango()
    R = construir_R(semanas)
    wf.generar_eventos(R)
    wf.seleccionar_relevantes(R)
    wf.normalizar_datasets(R)
    wf.clasificar(R)
    validacion = validacion_sklearn(R)
    tablas = resultados.construir(TABLA, R, SIZES, semanas, wf.Z_UMBRAL, wf.MAX_GAP, validacion)
    tablas[f"RESULT_POSTMORTEMS_{MES}"] = postmortems(tablas)
    for nombre, df in tablas.items():
        df.to_parquet(SALIDA / f"{nombre}.parquet", index=False)
    (SALIDA / "LEEME.txt").write_text(
        "Datos SINTÉTICOS de demostración (octubre de 2026) generados por generar_datos_demo.py.\n"
        "No son logs reales de SAP. Las IPs pertenecen a rangos reservados para documentación (RFC 5737).\n",
        encoding="utf-8")

    print(wf.resumen_corrida(R).to_string(index=False))
    rel = tablas[f"RESULT_EVENTS_{MES}"].query("RELEVANTE == 1 and STREAM == 'system' and WINDOW_SIZE_S == 300")
    print("\nRelevantes de System a 5 min:\n", rel[["EVENTO_ID", "INICIO", "N_VENTANAS", "Z_MAX", "TIPO_ATAQUE",
                                                    "CONFIANZA"]].to_string(index=False))
    llm = tablas[f"RESULT_EVENTS_{MES}"].query("STREAM == 'llm' and WINDOW_SIZE_S == 300")
    print("\nMáximo |z| en LLM a 5 min:", round(float(llm["Z_MAX"].max()), 2))
    print("\nPostmortems:", len(tablas[f"RESULT_POSTMORTEMS_{MES}"]))
    print(tablas[f"RESULT_POSTMORTEMS_{MES}"][["POSTMORTEM_ID", "TIPO_ATAQUE", "INICIO"]].to_string(index=False))
    print(f"\nArchivos en {SALIDA}:", ", ".join(sorted(p.name for p in SALIDA.glob('*.parquet'))))


if __name__ == "__main__":
    main()
