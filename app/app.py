"""Dashboard — Alerta temprana de empresa en funcionamiento (NIA 570) · Solemne III · Grupo 10.

Ejecutar localmente desde la raíz del proyecto:   streamlit run app/app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))  # para importar src/ también en Streamlit Community Cloud
from src.features import RATIOS, agregar_variables, preparar  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Configuración y constantes
# ----------------------------------------------------------------------------------------------
st.set_page_config(page_title="Alerta NIA 570 · Grupo 10", page_icon="📊", layout="wide")

COLOR_SANA = "#257de0"     # azul  (categoría 1)
COLOR_QUIEBRA = "#f47230"  # naranjo (categoría 2)
COLOR_NEUTRO = "#8a8a8a"   # líneas de referencia (umbral)

# Variables mínimas que debe traer un registro para evaluarlo: alimentan las alertas NIA 570 y la
# variable más importante del modelo (sint_zieba = Attr22·Attr25 + Attr27). Attr27 es obligatoria porque
# su FALTANTE está muy asociado a la quiebra en los datos de entrenamiento (30,7 % vs 5,3 %, Cuaderno 3,
# sección 6.3): dejarla vacía eleva el puntaje por un artefacto de la recolección, no por el riesgo real.
OBLIGATORIAS = ["Attr1", "Attr4", "Attr10", "Attr22", "Attr25", "Attr27"]
AVISO_ATTR27 = ("Attr27 (resultado operacional / gastos financieros) es obligatoria: en los datos de entrenamiento, que falte "
                "se asocia a 31 % de quiebras por cómo se recolectaron los datos, y el modelo marcaría al cliente casi "
                "siempre. Si el cliente no tiene gastos financieros, Attr27 no se puede calcular y el modelo no es "
                "aplicable: evalúelo con el juicio profesional habitual.")
MAX_FILAS = 5000
# En entrenamiento el 99,7 % de las empresas tiene ≤ 8 ratios vacíos. Con muchos más, la imputación por
# medianas crea combinaciones incoherentes que el modelo puntúa como riesgosas: se rechaza el registro.
MAX_VACIOS = 10

DESCRIPCION = {
    "Attr1": "utilidad neta / activos totales",
    "Attr2": "pasivos totales / activos totales",
    "Attr3": "capital de trabajo / activos totales",
    "Attr4": "activo corriente / pasivo corriente (liquidez corriente)",
    "Attr5": "[(caja + valores CP + cuentas por cobrar − pasivo CP) / (gastos oper. − depreciación)]·365",
    "Attr6": "utilidades retenidas / activos totales",
    "Attr7": "EBIT / activos totales",
    "Attr8": "valor libro del patrimonio / pasivos totales",
    "Attr9": "ventas / activos totales",
    "Attr10": "patrimonio / activos totales",
    "Attr11": "(utilidad bruta + partidas extraord. + gastos financieros) / activos totales",
    "Attr12": "utilidad bruta / pasivo corriente",
    "Attr13": "(utilidad bruta + depreciación) / ventas",
    "Attr14": "(utilidad bruta + intereses) / activos totales",
    "Attr15": "(pasivos totales·365) / (utilidad bruta + depreciación)",
    "Attr16": "(utilidad bruta + depreciación) / pasivos totales",
    "Attr17": "activos totales / pasivos totales",
    "Attr18": "utilidad bruta / activos totales",
    "Attr19": "utilidad bruta / ventas",
    "Attr20": "(inventario·365) / ventas",
    "Attr21": "ventas (año n) / ventas (año n−1)",
    "Attr22": "resultado operacional / activos totales",
    "Attr23": "utilidad neta / ventas",
    "Attr24": "utilidad bruta (3 años) / activos totales",
    "Attr25": "(patrimonio − capital social) / activos totales",
    "Attr26": "(utilidad neta + depreciación) / pasivos totales",
    "Attr27": "resultado operacional / gastos financieros",
    "Attr28": "capital de trabajo / activo fijo",
    "Attr29": "logaritmo de los activos totales (tamaño)",
    "Attr30": "(pasivos totales − caja) / ventas",
    "Attr31": "(utilidad bruta + intereses) / ventas",
    "Attr32": "(pasivo corriente·365) / costo de ventas",
    "Attr33": "gastos operacionales / pasivo corriente",
    "Attr34": "gastos operacionales / pasivos totales",
    "Attr35": "utilidad por ventas / activos totales",
    "Attr36": "ventas totales / activos totales",
    "Attr37": "(activo corriente − inventario) / pasivo largo plazo (vacío si no hay deuda LP)",
    "Attr38": "capital permanente / activos totales",
    "Attr39": "utilidad por ventas / ventas",
    "Attr40": "(activo corriente − inventario − cuentas por cobrar) / pasivo corriente",
    "Attr41": "pasivos totales / ((resultado oper. + depreciación)·12/365)",
    "Attr42": "resultado operacional / ventas",
    "Attr43": "rotación de cuentas por cobrar + inventario (días)",
    "Attr44": "(cuentas por cobrar·365) / ventas",
    "Attr45": "utilidad neta / inventario",
    "Attr46": "(activo corriente − inventario) / pasivo corriente (prueba ácida)",
    "Attr47": "(inventario·365) / costo de ventas",
    "Attr48": "EBITDA / activos totales",
    "Attr49": "EBITDA / ventas",
    "Attr50": "activo corriente / pasivos totales",
    "Attr51": "pasivo corriente / activos totales",
    "Attr52": "(pasivo corriente·365) / costo de ventas",
    "Attr53": "patrimonio / activo fijo",
    "Attr54": "capital permanente / activo fijo",
    "Attr55": "capital de trabajo (miles de zlotys)",
    "Attr56": "(ventas − costo de ventas) / ventas",
    "Attr57": "(activo corriente − inventario − pasivo CP) / (ventas − utilidad bruta − depreciación)",
    "Attr58": "costos totales / ventas totales",
    "Attr59": "pasivo largo plazo / patrimonio",
    "Attr60": "ventas / inventario",
    "Attr61": "ventas / cuentas por cobrar",
    "Attr62": "(pasivo corriente·365) / ventas",
    "Attr63": "ventas / pasivo corriente",
    "Attr64": "ventas / activo fijo",
    "attr37_faltante": "Attr37 faltante (sin deuda de largo plazo)",
    "z_altman": "Z' de Altman (empresas privadas)",
    "patrimonio_negativo": "patrimonio negativo (1 = sí)",
    "n_alertas_nia570": "n.º de alertas NIA 570 (0–3)",
    "sint_zieba": "variable sintética Attr22·Attr25 + Attr27",
}


def etiqueta(v: str) -> str:
    return f"{v} — {DESCRIPCION.get(v, v)}"


def fmt(x: float, dec: int = 1) -> str:
    """Número con coma decimal y punto de miles (formato chileno)."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x: float, dec: int = 1) -> str:
    return fmt(100 * x, dec) + " %"


# ----------------------------------------------------------------------------------------------
# Carga de artefactos
# ----------------------------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(APP / "modelo.joblib")


@st.cache_data
def cargar_datos():
    prueba = pd.read_csv(APP / "prueba_con_puntajes.csv", index_col="id_original")
    ref = pd.read_csv(APP / "referencia_entrenamiento.csv", index_col="variable")
    ejemplo = pd.read_csv(APP / "ejemplo_clientes.csv")
    return prueba, ref, ejemplo


paquete = cargar_modelo()
modelo, UMBRAL, FEATURES = paquete["modelo"], float(paquete["umbral"]), paquete["features"]
prueba, REF, EJEMPLO = cargar_datos()
y_prueba, s_prueba = prueba["class"].to_numpy(), prueba["puntaje"].to_numpy()
N_PRUEBA, N_QUIEBRAS = len(prueba), int(y_prueba.sum())


def resumen_umbral(y, s, u):
    """Indicadores de la decisión 'revisar si puntaje ≥ u'."""
    pred = s >= u
    vp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    vn = int((~pred & (y == 0)).sum())
    return dict(vp=vp, fp=fp, fn=fn, vn=vn, alertas=vp + fp,
                recall=vp / (vp + fn) if vp + fn else np.nan,
                precision=vp / (vp + fp) if vp + fp else np.nan,
                tasa_no_marcadas=fn / (fn + vn) if fn + vn else np.nan)


def grafico_confusion(r, titulo):
    z = [[r["vn"], r["fp"]], [r["fn"], r["vp"]]]
    texto = [[f"{r['vn']}<br>sanas no revisadas", f"{r['fp']}<br>falsas alarmas"],
             [f"{r['fn']}<br>quiebras NO detectadas", f"{r['vp']}<br>quiebras detectadas"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Sin alerta (no revisar)", "Con alerta (revisar)"], y=["Sana (clase 0)", "Quebró (clase 1)"],
        text=texto, texttemplate="%{text}", textfont=dict(size=14),
        colorscale=[[0, "#e8f1fc"], [1, "#1a5fb0"]], showscale=False,
        hovertemplate="Real: %{y}<br>Predicción: %{x}<br>Empresas: %{z}<extra></extra>", xgap=2, ygap=2))
    fig.update_layout(title=titulo, height=340, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title="Predicción del modelo", yaxis_title="Resultado real a 1 año",
                      yaxis=dict(autorange="reversed"))
    return fig


# ----------------------------------------------------------------------------------------------
# Validación y predicción de registros nuevos (requisitos 9.3 y 9.4)
# ----------------------------------------------------------------------------------------------
def validar_y_predecir(crudo: pd.DataFrame, desde_formulario: bool = False):
    """Devuelve (resultados, mensajes). Nunca lanza excepciones por datos malos."""
    errores, avisos = [], []
    df = crudo.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Admite A1..A64 / X1..X64 además de Attr1..Attr64
    renombrar = {}
    for c in df.columns:
        for pref in ("A", "X", "attr", "ATTR"):
            if c.startswith(pref) and c[len(pref):].isdigit() and 1 <= int(c[len(pref):]) <= 64:
                renombrar[c] = f"Attr{int(c[len(pref):])}"
    df = df.rename(columns=renombrar)

    presentes = [c for c in RATIOS if c in df.columns]
    if not presentes:
        errores.append("El archivo no tiene ninguna columna de ratios. Las columnas deben llamarse "
                       "Attr1 … Attr64 (descargue la plantilla).")
        return None, errores, avisos
    faltan_oblig = [c for c in OBLIGATORIAS if c not in df.columns]
    if faltan_oblig:
        errores.append("Faltan columnas obligatorias: " + ", ".join(faltan_oblig) + ". Sin ellas no se puede "
                       "calcular ni las alertas NIA 570 ni la variable más importante del modelo.")
        return None, errores, avisos
    if len(df) == 0:
        errores.append("El archivo no tiene filas.")
        return None, errores, avisos
    if len(df) > MAX_FILAS:
        avisos.append(f"El archivo tiene {len(df)} filas; se evalúan solo las primeras {MAX_FILAS}.")
        df = df.head(MAX_FILAS)

    ausentes = [c for c in RATIOS if c not in df.columns]
    if ausentes:
        avisos.append(f"{len(ausentes)} columna(s) no vienen en el archivo y se completarán con la mediana de "
                      f"entrenamiento: {', '.join(ausentes[:12])}{' …' if len(ausentes) > 12 else ''}."
                      + (" Ojo: sin Attr37 se asume que la empresa NO tiene deuda de largo plazo."
                         if "Attr37" in ausentes else ""))
        for c in ausentes:
            df[c] = np.nan

    nombre = df["empresa"].astype(str) if "empresa" in df.columns else pd.Series(
        [f"Fila {i + 1}" for i in range(len(df))], index=df.index)

    X = pd.DataFrame(index=df.index)
    problemas = {i: [] for i in df.index}
    for c in RATIOS:
        original = df[c]
        if original.dtype == object:  # admite coma decimal
            original = original.astype(str).str.strip().str.replace(",", ".", regex=False)
            original = original.where(~original.isin(["", "nan", "NaN", "None"]))
        num = pd.to_numeric(original, errors="coerce")
        texto_malo = num.isna() & original.notna()
        num = num.where(np.isfinite(num))  # infinitos → inválidos
        infinito = num.isna() & ~texto_malo & original.notna()
        for i in df.index[texto_malo]:
            problemas[i].append(f"{c} = «{df.at[i, c]}» no es un número")
        for i in df.index[infinito]:
            problemas[i].append(f"{c} es infinito")
        X[c] = num

    filas = []
    for i in df.index:
        motivos_error = [p for p in problemas[i]]
        faltan = [c for c in OBLIGATORIAS if pd.isna(X.at[i, c])]
        if faltan:
            motivos_error.append("faltan valores obligatorios: " + ", ".join(faltan)
                                 + (" (Attr27 vacío no se imputa: ver aviso)" if "Attr27" in faltan else ""))
        n_vacios = int(X.loc[i, [c for c in RATIOS if c != "Attr37"]].isna().sum())
        if n_vacios > MAX_VACIOS and not faltan:
            motivos_error.append(f"tiene {n_vacios} ratios vacíos (máximo {MAX_VACIOS}); con tantos datos "
                                 "faltantes el puntaje no es confiable")
        fuera = [c for c in RATIOS if pd.notna(X.at[i, c])
                 and not (REF.at[c, "min"] <= X.at[i, c] <= REF.at[c, "max"])]
        raros = [c for c in RATIOS if pd.notna(X.at[i, c]) and c not in fuera
                 and not (REF.at[c, "p01"] <= X.at[i, c] <= REF.at[c, "p99"])]
        filas.append(dict(idx=i, empresa=nombre[i], error="; ".join(motivos_error), n_vacios=n_vacios,
                          fuera=fuera, raros=raros))
    info = pd.DataFrame(filas).set_index("idx")

    validas = info.index[info["error"] == ""]
    puntajes = pd.Series(np.nan, index=df.index)
    if len(validas):
        Xv = agregar_variables(preparar(X.loc[validas]))[FEATURES]
        puntajes.loc[validas] = modelo.predict_proba(Xv)[:, 1]
        alertas = Xv["n_alertas_nia570"]
    else:
        alertas = pd.Series(dtype=float)

    res = pd.DataFrame({
        "Empresa": info["empresa"],
        "Puntaje de riesgo": puntajes,
        "Clase predicha": np.where(puntajes.isna(), "—  no evaluada",
                                   np.where(puntajes >= UMBRAL, "⚠ Riesgo de quiebra → revisar",
                                            "✓ Sin alerta")),
        "Alertas NIA 570": alertas.reindex(df.index),
        "Valores vacíos (imputados)": info["n_vacios"],
        "Fuera del rango de entrenamiento": info["fuera"].apply(lambda l: ", ".join(l)),
        "Problema": info["error"],
    })
    n_err = int((info["error"] != "").sum())
    if n_err and not desde_formulario:
        errores.append(f"{n_err} fila(s) no se evaluaron por datos inválidos o incompletos; el motivo aparece en "
                       "la columna «Problema».")
    n_fuera = int((info["fuera"].str.len() > 0).sum())
    if n_fuera:
        avisos.append(f"{n_fuera} fila(s) tienen valores fuera del rango visto en entrenamiento: el modelo "
                      "extrapola y su puntaje es menos confiable. Revise si hay errores de digitación.")
    n_imp = int(((info["n_vacios"] > 0) & (info["error"] == "")).sum())
    if n_imp:
        avisos.append(f"{n_imp} fila(s) tienen ratios vacíos que se completaron con la mediana de entrenamiento.")
    return res, errores, avisos


# ----------------------------------------------------------------------------------------------
# Barra lateral: contexto y fuente (requisito 9.6)
# ----------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Alerta temprana NIA 570")
    st.markdown(
        "**Para quién:** el socio a cargo del encargo de auditoría.\n\n"
        "**Decisión:** en la planificación, ¿a qué clientes manufactureros aplicar procedimientos "
        "adicionales de *empresa en funcionamiento* (NIA 570, horizonte de 12 meses)?\n\n"
        "**Qué hace el modelo:** con los ratios del último estado financiero estima el riesgo de que la "
        "empresa quiebre dentro del año siguiente y la marca para revisión si su puntaje supera el umbral.")
    st.divider()
    st.markdown(
        "**Fuente de datos:** *Polish Companies Bankruptcy* (UCI Machine Learning Repository, "
        "[DOI 10.24432/C5F600](https://doi.org/10.24432/C5F600), CC BY 4.0). Empresas manufactureras "
        "polacas (base EMIS); quiebras 2007–2013, sanas 2000–2012. Se usa el archivo *5year* "
        "(quiebra dentro de 1 año) de una muestra estratificada del 80 % (semilla 10).\n\n"
        "Zięba, Tomczak y Tomczak (2016), *Expert Systems with Applications*, 58, 93–101.")
    st.divider()
    st.caption("Solemne III · Introducción a la Ciencia de Datos · USS · Grupo 10")

# ----------------------------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------------------------
st.title("¿Qué clientes revisar por riesgo de empresa en funcionamiento?")
st.markdown(
    "Modelo de clasificación (gradient boosting) que detecta empresas manufactureras con riesgo de "
    "**quiebra dentro de 12 meses** a partir de 64 ratios financieros. Es una herramienta de **priorización** "
    "para la planificación de la auditoría, no un juicio sobre la empresa: la conclusión NIA 570 la "
    "sigue tomando el auditor con evidencia adicional.")

tab_res, tab_exp, tab_eval, tab_lim = st.tabs(
    ["📈 Resultados y hallazgo", "🎚️ Explorar umbral y segmentos", "🏭 Evaluar un cliente", "ℹ️ Método y limitaciones"])

# ----------------------------------------------------------------------------------------------
# Pestaña 1: resultados del modelo elegido sobre la prueba (9.2) + hallazgo (9.6)
# ----------------------------------------------------------------------------------------------
with tab_res:
    m, base = paquete["metricas_prueba"], paquete["metricas_linea_base"]
    r0 = resumen_umbral(y_prueba, s_prueba, UMBRAL)
    st.subheader("Desempeño en el conjunto de prueba")
    st.caption(f"{fmt(N_PRUEBA, 0)} empresas nunca usadas para entrenar ni para elegir el umbral; {N_QUIEBRAS} "
               f"quebraron dentro de un año ({pct(N_QUIEBRAS / N_PRUEBA)}). Umbral de alerta: puntaje ≥ "
               f"{fmt(UMBRAL, 3)}, fijado por validación cruzada antes de ver la prueba.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall (quiebras detectadas)", pct(m["recall"]), help="De las empresas que quebraron, "
              "qué proporción recibió alerta. Criterio de éxito: ≥ 75 %.")
    c2.metric("Precisión de las alertas", pct(m["precisión"]), help="De las empresas con alerta, qué "
              "proporción quebró. Criterio de éxito: ≥ 25 %. Con 6,9 % de quiebras, alertar al azar daría ~7 %.")
    c3.metric("Clientes a revisar", f"{int(m['alertas'])} de {fmt(N_PRUEBA, 0)}",
              f"{pct(m['alertas'] / N_PRUEBA)} de la cartera", delta_color="off")
    c4.metric("Área bajo la curva PR (AP)", fmt(m["AP"], 3), help="Resume la calidad del ranking en "
              "todos los umbrales (1 = perfecto; azar ≈ 0,07).")
    m27 = paquete.get("metricas_prueba_attr27_informado")
    st.success(f"**Criterio de éxito cumplido en la prueba completa** (definido antes de modelar): recall "
               f"{pct(m['recall'])} ≥ 75 % y precisión {pct(m['precisión'])} ≥ 25 % (Cuaderno 3, sección 7).")
    if m27:
        st.warning(f"**Cumplimiento parcial con estados financieros completos.** En las empresas de la prueba con Attr27 "
                   f"informado, el recall es {pct(m27['recall'])} y la precisión {pct(m27['precisión'])}, cuyo intervalo "
                   "de confianza incluye el 25 %. Parte del desempeño global viene de empresas a las que les falta Attr27, "
                   "un rasgo de cómo se recolectaron los datos (Cuaderno 3, sección 6.3).")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.plotly_chart(grafico_confusion(r0, "Matriz de confusión — gradient boosting (prueba)"),
                        width="stretch")
        st.caption("Cada celda cuenta empresas. Lo más costoso para el auditor es la celda «quiebras NO "
                   "detectadas» (riesgo de emitir una opinión sin advertir la incertidumbre); las falsas "
                   "alarmas cuestan horas de revisión adicional.")
    with col_b:
        comp = pd.DataFrame({
            "Modelo": ["Árbol de decisión (prof. 3) — línea base", "Gradient boosting — elegido"],
            "Recall": [base["recall"], m["recall"]], "Precisión": [base["precisión"], m["precisión"]],
            "Alertas": [base["alertas"], m["alertas"]]})
        fig = go.Figure()
        for met, color in [("Recall", COLOR_SANA), ("Precisión", COLOR_QUIEBRA)]:
            fig.add_bar(y=comp["Modelo"], x=comp[met], name=met, orientation="h", marker_color=color,
                        text=[pct(v) for v in comp[met]], textposition="outside",
                        hovertemplate="%{y}<br>" + met + ": %{x:.1%}<extra></extra>")
        fig.add_vline(x=0.75, line_dash="dot", line_color=COLOR_SANA, annotation_text="meta recall 75 %",
                      annotation_position="top")
        fig.add_vline(x=0.25, line_dash="dot", line_color=COLOR_QUIEBRA, annotation_text="meta precisión 25 %",
                      annotation_position="bottom")
        fig.update_layout(title="Comparación con la línea base (prueba)", barmode="group", height=340,
                          xaxis=dict(title="Proporción", tickformat=".0%", range=[0, 1.08]),
                          margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25),
                          bargap=0.3, bargroupgap=0.08)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"El gradient boosting detecta más quiebras con menos alertas ({int(m['alertas'])} frente a "
                   f"{int(base['alertas'])} del árbol simple), es decir, menos horas de revisión.")

    st.subheader("Hallazgo e implicación para la decisión")
    h1, h2 = st.columns([1, 1])
    with h1:
        marcadas = r0["alertas"]
        no_marc = r0["fn"] + r0["vn"]
        fig = go.Figure(go.Bar(
            x=["Con alerta (revisar)", "Sin alerta"],
            y=[r0["precision"], r0["tasa_no_marcadas"]],
            marker_color=[COLOR_QUIEBRA, COLOR_SANA],
            text=[f"{pct(r0['precision'])}<br>({r0['vp']} de {marcadas})",
                  f"{pct(r0['tasa_no_marcadas'])}<br>({r0['fn']} de {no_marc})"], textposition="outside",
            hovertemplate="%{x}: %{y:.1%} quebró<extra></extra>"))
        fig.add_hline(y=N_QUIEBRAS / N_PRUEBA, line_dash="dot", line_color=COLOR_NEUTRO,
                      annotation_text=f"promedio de la cartera {pct(N_QUIEBRAS / N_PRUEBA)}")
        fig.update_layout(title="Tasa de quiebra a 12 meses según la alerta (prueba)", height=330,
                          yaxis=dict(title="% de empresas que quebró", tickformat=".0%", range=[0, 0.5]),
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with h2:
        st.markdown(
            f"**Hallazgo.** El modelo marca a **{pct(marcadas / N_PRUEBA, 0)}** de las empresas "
            f"({marcadas} de {fmt(N_PRUEBA, 0)}) y entre ellas quiebra el **{pct(r0['precision'], 0)}**, frente a solo "
            f"el **{pct(r0['tasa_no_marcadas'])}** de las no marcadas. Concentrar la revisión en ese grupo "
            f"cubre el **{pct(r0['recall'], 0)}** de las quiebras.\n\n"
            "**Implicación.** El socio puede asignar los procedimientos adicionales de empresa en funcionamiento "
            "(flujos proyectados, confirmación de financiamiento, hechos posteriores) a cerca de 1 de cada 6 "
            "clientes, en vez de distribuirlos por igual. Como 6 de cada 10 alertas son falsas alarmas, la "
            "alerta **justifica revisar, no concluir**: nunca debe usarse por sí sola para incluir un párrafo "
            "de incertidumbre material.\n\n"
            "**Antes de aplicarlo:** un piloto con clientes actuales y datos recientes (los datos son de "
            "2000–2013 y de Polonia).")
        st.caption("Fuente: Cuaderno 3, tabla de perfil por alerta (conjunto de prueba).")

    st.subheader("¿Qué variables usa más el modelo?")
    imp = pd.Series(paquete["importancia"]).sort_values()
    fig = go.Figure(go.Bar(
        x=imp.values, y=[f"{k} · {DESCRIPCION.get(k, k)[:55]}" for k in imp.index], orientation="h",
        marker_color=COLOR_SANA, hovertemplate="%{y}<br>Caída del AP: %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Importancia por permutación (15 principales, prueba)", height=480,
                      xaxis_title="Caída del área PR al desordenar la variable (más = más importante)",
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("La variable más influyente, sint_zieba (Attr22·Attr25 + Attr27), equivale en la práctica a la cobertura "
               "de gastos financieros (Attr27), incluido su faltante (correlación de Spearman 0,99). Le siguen la caída "
               "de ventas (Attr21) y la carga de gastos operacionales frente a la deuda (Attr34). La importancia indica "
               "uso por el modelo, no causalidad.")

# ----------------------------------------------------------------------------------------------
# Pestaña 2: controles de exploración (9.6)
# ----------------------------------------------------------------------------------------------
with tab_exp:
    st.subheader("¿Cuántos clientes revisar y cuántas quiebras se detectarían?")
    st.markdown("Mueva el umbral y filtre la cartera: todos los indicadores y gráficos de esta pestaña se "
                "recalculan sobre el **conjunto de prueba**. Un umbral más bajo detecta más quiebras pero exige "
                "revisar más clientes.")
    st.caption(f"Exploración **ilustrativa**: el umbral oficial ({fmt(UMBRAL, 3)}) se fijó con validación cruzada en "
               "entrenamiento, antes de ver la prueba. Elegir otro umbral mirando esta pestaña sería ajustar el modelo "
               "con los datos de prueba; un cambio de umbral debe validarse con datos de la firma (piloto).")

    tamaño = pd.qcut(prueba["Attr29"], 3, labels=["Pequeñas", "Medianas", "Grandes"])
    f1, f2, f3 = st.columns([2, 1.3, 1.3])
    with f1:
        umbral_usr = st.select_slider(
            "Umbral de alerta (puntaje mínimo para revisar)",
            options=sorted(set(np.round(np.geomspace(0.005, 0.9, 60), 3).tolist()) | {UMBRAL, 0.5}),
            value=UMBRAL, format_func=lambda x: fmt(x, 3), help=f"Valor del modelo: {fmt(UMBRAL, 3)} (elegido por validación cruzada "
                                         "para lograr recall ≥ 80 %). 0,5 es el umbral «por defecto».")
    with f2:
        tam_sel = st.multiselect("Tamaño de empresa (terciles de activos, Attr29)",
                                 ["Pequeñas", "Medianas", "Grandes"], default=["Pequeñas", "Medianas", "Grandes"])
    with f3:
        al_sel = st.multiselect("N.º de alertas NIA 570 (patrimonio neg., pérdida, liquidez < 1)",
                                [0, 1, 2, 3], default=[0, 1, 2, 3])

    filtro = tamaño.isin(tam_sel).to_numpy() & prueba["n_alertas_nia570"].isin(al_sel).to_numpy()
    if filtro.sum() == 0:
        st.warning("Ninguna empresa cumple los filtros elegidos. Seleccione al menos un tamaño y un número de alertas.")
    else:
        y_f, s_f = y_prueba[filtro], s_prueba[filtro]
        r = resumen_umbral(y_f, s_f, umbral_usr)
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Empresas en el segmento", fmt(filtro.sum(), 0),
                  f"{int(y_f.sum())} quebraron ({pct(y_f.mean())})", delta_color="off")
        k2.metric("Clientes a revisar", f"{r['alertas']}", f"{pct(r['alertas'] / len(y_f))} del segmento",
                  delta_color="off")
        k3.metric("Quiebras detectadas (recall)", pct(r["recall"]) if not np.isnan(r["recall"]) else "—",
                  f"{r['vp']} de {r['vp'] + r['fn']}", delta_color="off")
        k4.metric("Precisión de las alertas", pct(r["precision"]) if not np.isnan(r["precision"]) else "—",
                  f"{r['fp']} falsas alarmas", delta_color="off")
        k5.metric("Quiebras sin alerta", f"{r['fn']}", "riesgo de auditoría", delta_color="off")
        prev = st.slider("Tasa de quiebra esperada en su cartera (%)", 0.5, 15.0, 6.9, 0.1,
                         help="La precisión depende de cuántas empresas quiebran. La prueba tiene 6,9 %, un artefacto de "
                              "cómo se armó el conjunto; ingrese la tasa de su cartera para estimar la precisión esperada.")
        if not np.isnan(r["recall"]) and (r["fp"] + r["vn"]) > 0:
            fpr = r["fp"] / (r["fp"] + r["vn"])
            pi = prev / 100
            prec_esp = r["recall"] * pi / (r["recall"] * pi + fpr * (1 - pi)) if r["recall"] * pi + fpr * (1 - pi) else np.nan
            e1, e2 = st.columns(2)
            e1.metric("Precisión esperada en su cartera", pct(prec_esp),
                      f"con {fmt(prev, 1)} % de quiebras (prueba: {pct(y_f.mean())})", delta_color="off")
            e2.metric("Alertas por cada 100 clientes", fmt(100 * (r["recall"] * pi + fpr * (1 - pi)), 1),
                      "con el mismo recall y la misma tasa de falsas alarmas", delta_color="off")
            st.caption("Cálculo: precisión = recall·p / (recall·p + tasa de falsas alarmas·(1 − p)), con p = tasa de "
                       "quiebra de su cartera. Supone que el modelo se comporta igual en su cartera, lo que debe verificarse.")
        if y_f.sum() < 15:
            st.info(f"El segmento tiene solo {int(y_f.sum())} quiebras: el recall y la precisión son muy inestables.")
        ok = (not np.isnan(r["recall"]) and r["recall"] >= 0.75) and (not np.isnan(r["precision"]) and r["precision"] >= 0.25)
        st.markdown(("✅ Con este umbral y segmento **se cumple** el criterio de éxito (recall ≥ 75 % y precisión ≥ 25 %)."
                     if ok else "❌ Con este umbral y segmento **no se cumple** el criterio de éxito "
                                "(recall ≥ 75 % y precisión ≥ 25 %)."))

        g1, g2 = st.columns(2)
        with g1:
            fig = go.Figure()
            bins = np.linspace(-4, 0, 33)
            centros = (bins[:-1] + bins[1:]) / 2
            for cls, nombre_c, color in [(0, "Sana", COLOR_SANA), (1, "Quebró", COLOR_QUIEBRA)]:
                v = np.log10(np.clip(s_f[y_f == cls], 1e-4, 1))
                cnt, _ = np.histogram(v, bins=bins)
                frac = cnt / max(cnt.sum(), 1)
                fig.add_bar(x=centros, y=frac, name=f"{nombre_c} (n={len(v)})", marker_color=color, opacity=0.7,
                            customdata=np.c_[10 ** bins[:-1], 10 ** bins[1:], cnt],
                            hovertemplate=nombre_c + "<br>puntaje %{customdata[0]:.4f}–%{customdata[1]:.4f}"
                                          "<br>%{customdata[2]} empresas (%{y:.1%} del grupo)<extra></extra>")
            fig.add_vline(x=np.log10(umbral_usr), line_color=COLOR_NEUTRO, line_width=2,
                          annotation_text=f"umbral {fmt(umbral_usr, 3)}", annotation_position="top left")
            fig.update_layout(title="Distribución del puntaje de riesgo por resultado real", barmode="overlay",
                              height=380, bargap=0.05, margin=dict(l=10, r=10, t=50, b=10),
                              xaxis=dict(title="Puntaje de riesgo (escala logarítmica)", tickvals=[-4, -3, -2, -1, 0],
                                         ticktext=["0,0001", "0,001", "0,01", "0,1", "1"]),
                              yaxis=dict(title="% de empresas de cada grupo", tickformat=".0%"),
                              legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")
            st.caption("Las empresas a la derecha de la línea reciben alerta. Las quiebras (naranjo) se concentran "
                       "en puntajes altos, pero se solapan con parte de las sanas: ese solape son las falsas alarmas.")
        with g2:
            if 0 < y_f.sum() < len(y_f):
                prec, rec, thr = precision_recall_curve(y_f, s_f)
                fig = go.Figure()
                fig.add_scatter(x=rec[:-1], y=prec[:-1], mode="lines", line=dict(color=COLOR_SANA, width=2),
                                name="Curva del modelo", customdata=thr,
                                hovertemplate="umbral %{customdata:.3f}<br>recall %{x:.1%}<br>precisión %{y:.1%}"
                                              "<extra></extra>")
                fig.add_shape(type="rect", x0=0.75, x1=1, y0=0.25, y1=1, line_width=0,
                              fillcolor="rgba(0,138,23,0.08)")
                fig.add_annotation(x=0.875, y=0.97, text="zona del criterio de éxito", showarrow=False,
                                   font=dict(size=11))
                if not np.isnan(r["precision"]):
                    fig.add_scatter(x=[r["recall"]], y=[r["precision"]], mode="markers", name="Umbral elegido",
                                    marker=dict(size=13, color=COLOR_QUIEBRA, line=dict(color="white", width=2)),
                                    hovertemplate="umbral actual<br>recall %{x:.1%}<br>precisión %{y:.1%}<extra></extra>")
                fig.update_layout(title="Compromiso entre detectar quiebras y evitar falsas alarmas", height=380,
                                  xaxis=dict(title="Recall (quiebras detectadas)", tickformat=".0%", range=[0, 1.02]),
                                  yaxis=dict(title="Precisión (alertas correctas)", tickformat=".0%", range=[0, 1.02]),
                                  margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig, width="stretch")
                st.caption("Cada punto de la curva es un umbral posible. El punto naranjo es el umbral elegido arriba.")
            else:
                st.info("El segmento tiene una sola clase: no se puede trazar la curva precisión-recall.")

        st.plotly_chart(grafico_confusion(r, f"Matriz de confusión con umbral {fmt(umbral_usr, 3)} (segmento filtrado)"),
                        width="stretch")

    st.divider()
    st.subheader("Comparar un ratio entre empresas sanas y quebradas")
    opciones = [v for v in FEATURES if v in prueba.columns]
    v_sel = st.selectbox("Ratio a comparar", opciones, index=opciones.index("Attr21"), format_func=etiqueta)
    valores = prueba[v_sel]
    p1, p99 = valores.quantile([0.01, 0.99])
    recortar = st.checkbox("Ocultar el 1 % de valores más extremos en cada cola (recomendado: hay ratios de millones)",
                           value=True)
    fig = go.Figure()
    for cls, nombre_c, color in [(0, "Sana", COLOR_SANA), (1, "Quebró", COLOR_QUIEBRA)]:
        v = valores[(prueba["class"] == cls) & (filtro if filtro.sum() else True)]
        if recortar:
            v = v[(v >= p1) & (v <= p99)]
        fig.add_box(x=v, name=f"{nombre_c} (n={v.notna().sum()})", marker_color=color, boxmean=True,
                    orientation="h", boxpoints=False)
    fig.update_layout(title=f"{v_sel}: {DESCRIPCION.get(v_sel, v_sel)} — por resultado real (segmento filtrado)",
                      height=300, xaxis_title=f"{v_sel} (valor del ratio)", showlegend=False,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    med = prueba[filtro].groupby("class")[v_sel].median() if filtro.sum() else prueba.groupby("class")[v_sel].median()
    st.caption(f"Mediana de {v_sel}: sanas {fmt(med.get(0, np.nan), 3)} · quebradas {fmt(med.get(1, np.nan), 3)}. "
               "La caja muestra el 50 % central; la línea punteada, la media. Respeta los filtros de tamaño y alertas.")

# ----------------------------------------------------------------------------------------------
# Pestaña 3: evaluar un cliente nuevo (9.3 y 9.4)
# ----------------------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluar un cliente nuevo")
    st.markdown("Ingrese los ratios del **último estado financiero anual** del cliente. Puede usar el formulario "
                "(un cliente) o cargar un archivo CSV (varios clientes). El resultado es la **clase predicha** "
                f"(alerta si el puntaje ≥ {fmt(UMBRAL, 3)}) y el **puntaje de riesgo**.")
    modo = st.radio("Forma de ingreso", ["Formulario", "Archivo CSV"], horizontal=True)

    if modo == "Formulario":
        claves = OBLIGATORIAS + [v for v in ["Attr27", "Attr21", "Attr34", "Attr29", "Attr39", "Attr56", "Attr24", "Attr9", "Attr58", "Attr46",
                                              "Attr42", "Attr6", "Attr5", "Attr2", "Attr3", "Attr7", "Attr8",
                                              "Attr37"] if v not in OBLIGATORIAS]
        resto = [c for c in RATIOS if c not in claves]

        def precargar(origen):
            if origen == "vaciar":
                valores_ini = {c: None for c in RATIOS}
            else:
                fila = EJEMPLO.iloc[int(origen)]
                valores_ini = {c: (None if pd.isna(fila[c]) else float(fila[c])) for c in RATIOS}
            for c, v in valores_ini.items():
                st.session_state[f"in_{c}"] = v

        b1, b2, b3, b4 = st.columns(4)
        b1.button("Ejemplo real: quebró (A)", on_click=precargar, args=(0,), width="stretch")
        b2.button("Ejemplo real: quebró (B)", on_click=precargar, args=(1,), width="stretch")
        b3.button("Ejemplo real: sana", on_click=precargar, args=(3,), width="stretch")
        b4.button("Vaciar formulario", on_click=precargar, args=("vaciar",), width="stretch")
        st.info(AVISO_ATTR27)
        st.caption("Los ejemplos son empresas reales del conjunto de prueba (el modelo no las vio al entrenar); "
                   "el ejemplo B es una quiebra que el modelo NO detecta. Los campos con * son obligatorios; los demás "
                   f"pueden quedar vacíos (hasta {MAX_VACIOS}) y se completan con la mediana de entrenamiento. Attr37 vacío "
                   "significa «sin deuda de largo plazo».")

        with st.form("form_cliente"):
            st.markdown("**Ratios clave**")
            cols = st.columns(3)
            for j, c in enumerate(claves):
                cols[j % 3].number_input(f"{c}{' *' if c in OBLIGATORIAS else ''}", value=None, key=f"in_{c}",
                                         format="%.6f", help=DESCRIPCION[c], placeholder=DESCRIPCION[c][:40])
            with st.expander(f"Otros {len(resto)} ratios (opcionales)"):
                cols = st.columns(3)
                for j, c in enumerate(resto):
                    cols[j % 3].number_input(c, value=None, key=f"in_{c}", format="%.6f", help=DESCRIPCION[c],
                                             placeholder=DESCRIPCION[c][:40])
            enviado = st.form_submit_button("Evaluar cliente", type="primary")

        if enviado:
            registro = pd.DataFrame([{c: st.session_state.get(f"in_{c}") for c in RATIOS}])
            registro.insert(0, "empresa", "Cliente del formulario")
            res, errores, avisos = validar_y_predecir(registro, desde_formulario=True)
            for e in errores:
                st.error(e)
            if res is not None and res["Problema"].iloc[0]:
                st.error("No se puede evaluar: " + res["Problema"].iloc[0] + f". Complete los campos marcados con * y "
                         f"deje como máximo {MAX_VACIOS} vacíos (puede partir de un ejemplo y editarlo).")
            elif res is not None:
                for a in avisos:
                    st.warning(a)
                p = float(res["Puntaje de riesgo"].iloc[0])
                alerta = p >= UMBRAL
                percentil = float((s_prueba < p).mean())
                o1, o2, o3 = st.columns(3)
                o1.metric("Clase predicha", "⚠ RIESGO → revisar" if alerta else "✓ Sin alerta")
                o2.metric("Puntaje de riesgo", fmt(p, 3), f"umbral {fmt(UMBRAL, 3)}", delta_color="off")
                o3.metric("Más riesgoso que", pct(percentil, 0) + " de la prueba")
                if alerta:
                    st.error("**Aplicar procedimientos adicionales de empresa en funcionamiento (NIA 570).** "
                             "Es una señal para revisar, no una conclusión: en la prueba, 6 de cada 10 alertas fueron "
                             "falsas alarmas. El puntaje ordena el riesgo; no es una probabilidad de quiebra.")
                else:
                    st.success("Sin alerta del modelo: procedimientos NIA 570 estándar. En la prueba, el modelo dejó "
                               "sin alerta a 12 de 98 quiebras: el juicio del auditor y otros indicios prevalecen.")
                fila = st.session_state
                lista = [("Patrimonio negativo (Attr10 < 0)", fila.get("in_Attr10")),
                         ("Pérdida neta (Attr1 < 0)", fila.get("in_Attr1")),
                         ("Liquidez corriente < 1 (Attr4)", fila.get("in_Attr4"))]
                cond = [lista[0][1] < 0, lista[1][1] < 0, lista[2][1] < 1]
                st.markdown("**Alertas NIA 570 (párr. A3):** " + " · ".join(
                    f"{'🔴' if c_ else '⚪'} {n}" for (n, _), c_ in zip(lista, cond)))
                # Explicación local: variables más usadas por el modelo, cliente vs medianas de entrenamiento
                Xc = agregar_variables(preparar(registro[RATIOS].astype(float)))
                top = [v for v in paquete["importancia"] if v in REF.index and "med_sanas" in REF.columns][:8]
                if top:
                    expl = pd.DataFrame({
                        "Variable": [etiqueta(v) for v in top],
                        "Este cliente": [Xc[v].iloc[0] for v in top],
                        "Mediana sanas": [REF.at[v, "med_sanas"] for v in top],
                        "Mediana quebradas": [REF.at[v, "med_quiebras"] for v in top]})
                    expl["Más parecido a"] = [
                        "—" if pd.isna(c) else ("quebradas ⚠" if abs(c - q) < abs(c - s_) else "sanas")
                        for c, s_, q in zip(expl["Este cliente"], expl["Mediana sanas"], expl["Mediana quebradas"])]
                    st.markdown("**¿Por qué este resultado?** Las 8 variables que más usa el modelo, comparadas con las "
                                "medianas de las empresas de entrenamiento (orientativo: el modelo combina las variables "
                                "de forma no lineal).")
                    st.dataframe(expl, hide_index=True, width="stretch",
                                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                                for c in ["Este cliente", "Mediana sanas", "Mediana quebradas"]})
                # Posición del cliente frente a la prueba
                fig = go.Figure()
                for cls, nombre_c, color in [(0, "Sanas (prueba)", COLOR_SANA), (1, "Quebradas (prueba)", COLOR_QUIEBRA)]:
                    v = np.clip(s_prueba[y_prueba == cls], 1e-4, 1)
                    fig.add_box(x=v, name=nombre_c, marker_color=color, boxpoints=False, orientation="h")
                fig.add_vline(x=max(p, 1e-4), line_color="#191919", line_width=3,
                              annotation_text=f"este cliente: {fmt(p, 3)}", annotation_position="top")
                fig.add_vline(x=UMBRAL, line_dash="dot", line_color=COLOR_NEUTRO, annotation_text="umbral",
                              annotation_position="bottom")
                fig.update_layout(title="¿Dónde queda este cliente frente a las empresas de la prueba?", height=260,
                                  xaxis=dict(title="Puntaje de riesgo (escala logarítmica)", type="log"),
                                  showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig, width="stretch")
                if res["Fuera del rango de entrenamiento"].iloc[0]:
                    st.info("Valores fuera del rango de entrenamiento: " + res["Fuera del rango de entrenamiento"].iloc[0])
    else:
        st.download_button("⬇ Descargar plantilla CSV (6 empresas de ejemplo)",
                           EJEMPLO.to_csv(index=False).encode("utf-8"), "plantilla_clientes.csv", "text/csv")
        st.caption("Formato: una fila por cliente; columnas Attr1 … Attr64 (también se aceptan A1…A64 o X1…X64) y "
                   "opcionalmente «empresa». Separador coma o punto y coma. Obligatorias: " + ", ".join(OBLIGATORIAS)
                   + f". Se aceptan hasta {MAX_VACIOS} ratios vacíos por fila. Los resultados se ordenan de mayor a menor "
                   "puntaje, para revisar primero los clientes más riesgosos según la capacidad del equipo.")
        st.caption(AVISO_ATTR27)
        archivo = st.file_uploader("Cargar archivo CSV", type=["csv", "txt"])
        if archivo is not None:
            try:
                bruto = archivo.getvalue()
                if len(bruto) > 20_000_000:
                    raise ValueError("el archivo supera 20 MB")
                texto = bruto.decode("utf-8-sig", errors="replace")
                sep = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
                from io import StringIO
                crudo = pd.read_csv(StringIO(texto), sep=sep, dtype=str)
            except Exception as exc:  # archivo vacío, binario o mal formado
                st.error(f"No se pudo leer el archivo como CSV ({exc}). Revise que sea texto separado por comas "
                         "y que tenga una fila de encabezados; puede partir de la plantilla.")
            else:
                res, errores, avisos = validar_y_predecir(crudo)
                for e in errores:
                    st.error(e)
                for a in avisos:
                    st.warning(a)
                if res is not None:
                    n_ok = int(res["Puntaje de riesgo"].notna().sum())
                    n_al = int((res["Puntaje de riesgo"] >= UMBRAL).sum())
                    q1, q2, q3 = st.columns(3)
                    q1.metric("Clientes evaluados", f"{n_ok} de {len(res)}")
                    q2.metric("Con alerta (revisar)", n_al)
                    q3.metric("Sin alerta", n_ok - n_al)
                    st.dataframe(
                        res.sort_values("Puntaje de riesgo", ascending=False), width="stretch",
                        hide_index=True,
                        column_config={"Puntaje de riesgo": st.column_config.ProgressColumn(
                            "Puntaje de riesgo", min_value=0.0, max_value=1.0, format="%.3f")})
                    st.download_button("⬇ Descargar resultados", res.to_csv(index=False).encode("utf-8"),
                                       "resultados_alerta_nia570.csv", "text/csv")

# ----------------------------------------------------------------------------------------------
# Pestaña 4: método y limitaciones
# ----------------------------------------------------------------------------------------------
with tab_lim:
    st.subheader("Cómo se construyó")
    st.markdown(
        "- **Datos:** 4.690 empresas del archivo *5year* (tras quitar 38 duplicados), 6,9 % quebró al año siguiente. "
        "Partición 70 % entrenamiento / 30 % prueba, estratificada, semilla 10.\n"
        "- **Preparación:** imputación con la mediana; Attr37 (43 % vacío) reemplazado por un indicador de faltante; "
        "4 variables nuevas (Z' de Altman, patrimonio negativo, n.º de alertas NIA 570, variable sintética de Zięba).\n"
        "- **Modelo:** `HistGradientBoostingClassifier` con pesos balanceados (learning rate 0,1; 15 hojas; "
        "150 iteraciones), elegido por validación cruzada de 5 particiones frente a un árbol de profundidad 3.\n"
        "- **Umbral:** mayor umbral con recall fuera de partición ≥ 80 % → 0,077, fijado antes de mirar la prueba.\n"
        "- **Código:** cuadernos 01–03 del repositorio (`notebooks/`).")
    st.subheader("Limitaciones que el socio debe conocer")
    st.markdown(
        "1. **Prueba pequeña:** solo 98 quiebras; el recall real podría estar entre 81 % y 94 %.\n"
        "2. **La precisión depende de la prevalencia:** si en la cartera real quiebra menos del 6,9 %, habrá más "
        "falsas alarmas por cada quiebra detectada.\n"
        "3. **Validez externa:** empresas polacas manufactureras de 2000–2013; no se probó en Chile ni con datos recientes.\n"
        "4. **El puntaje no es una probabilidad calibrada:** sirve para ordenar a los clientes y compararlos con el "
        "umbral; 0,077 no significa «7,7 % de riesgo».\n"
        "5. **Sin identificador de empresa:** no se puede descartar que una misma empresa (por ejemplo, con estados "
        "financieros casi idénticos) quede en entrenamiento y prueba; se revisaron 11 casi duplicados y no cambian las métricas.\n"
        "6. **Dependencia del faltante de Attr27:** con estados financieros completos la precisión baja a ~26 % "
        "(Cuaderno 3, sección 6.3). Por eso el dashboard exige Attr27.\n"
        "7. **Periodos distintos por clase:** quiebras y empresas activas vienen de periodos distintos y no hay año "
        "calendario; el modelo podría captar diferencias de época. Un piloto debe validar en forma temporal.\n"
        "8. **No reemplaza el juicio profesional** ni otros indicios de la NIA 570 (litigios, pérdida de clientes clave, "
        "incumplimientos de covenants), que no están en los datos.")
