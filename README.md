# Solemne III — Predicción de quiebra de empresas (Grupo 10)

Proyecto CRISP-DM de la asignatura *Introducción a la Ciencia de Datos* (Universidad San Sebastián).
Conjunto de datos: **Polish Companies Bankruptcy** (UCI, DOI [10.24432/C5F600](https://doi.org/10.24432/C5F600)).

Semilla aleatoria en todo el proyecto: **10**.

## Estructura

```
Datos/                  Datos originales de UCI (5 archivos ARFF + documentación + paper)
data/processed/         Datos generados por los cuadernos (muestra del 80 %, train/test)
notebooks/              Cuadernos Jupyter (ejecutar en orden)
  01_comprension_datos.ipynb   Requisitos 2.2–2.7
  02_preparacion_datos.ipynb   Requisitos 3.1–3.6 (genera train.csv y test.csv)
  03_modelado_evaluacion.ipynb Requisitos 4.x, 5.x, 6.x (genera app/modelo.joblib; ~15 min)
src/features.py         Variables nuevas compartidas por cuadernos y dashboard
src/generar_archivos_app.py  Genera los archivos auxiliares del dashboard (rangos y plantilla CSV)
app/                    Dashboard (Streamlit + Plotly)
  app.py                       Aplicación
  modelo.joblib                Modelo final + umbral + métricas (generado por el Cuaderno 3)
  prueba_con_puntajes.csv      Conjunto de prueba con puntajes (generado por el Cuaderno 3)
  referencia_entrenamiento.csv Rangos de entrenamiento para validar entradas
  ejemplo_clientes.csv         Plantilla de carga (6 empresas del conjunto de prueba)
  requirements.txt             Dependencias mínimas del dashboard
informe/                Informe en LaTeX (informe.tex → compilar con XeLaTeX) y revisión con IA (revision_ia/)
requirements.txt        Dependencias
```

## Cómo ejecutar los cuadernos

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/
```

Ejecutar los cuadernos en orden (01 → 02 → 03). El Cuaderno 1 genera `data/processed/muestra_80_grupo10.csv`,
que usan los siguientes.

## Dashboard (requisito 9)

Aplicación pública: **URL_PENDIENTE** (Streamlit Community Cloud).

Dirigido al socio a cargo del encargo de auditoría: muestra las métricas del modelo en el conjunto de prueba,
permite explorar el umbral de alerta y segmentos de la cartera, y evaluar clientes nuevos (formulario o CSV).

### Ejecutarla localmente

Desde la **raíz** del proyecto (la app importa `src/features.py`):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r app/requirements.txt
streamlit run app/app.py
```

Se abre en <http://localhost:8501>. No necesita los datos originales: solo los archivos de `app/` y `src/`.
Si se reentrena el modelo (Cuaderno 3), regenerar los archivos auxiliares con `python -m src.generar_archivos_app`.

### Cargar clientes por CSV

Una fila por cliente, columnas `Attr1` … `Attr64` (o `A1`…`A64`) y opcionalmente `empresa`. Obligatorias:
`Attr1`, `Attr4`, `Attr10`, `Attr22`, `Attr25` y `Attr27` (su faltante está asociado a la quiebra por cómo se
recolectaron los datos, Cuaderno 3, sección 6.3); se aceptan hasta 10 ratios vacíos por fila (se imputan con la
mediana de entrenamiento). La plantilla se descarga desde la misma app (`app/ejemplo_clientes.csv`).

### Publicar en Streamlit Community Cloud

1. Subir el proyecto a un repositorio **público** de GitHub (incluyendo `app/` y `src/`).
2. En <https://share.streamlit.io> → *Create app* → elegir el repositorio, rama `main` y archivo principal `app/app.py`.
   En *Advanced settings* elegir Python 3.12 o 3.13.
3. Probar la URL en una ventana de incógnito (debe abrir sin iniciar sesión).
