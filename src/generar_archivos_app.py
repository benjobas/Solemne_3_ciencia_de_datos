"""Genera los archivos auxiliares del dashboard (Grupo 10). Ejecutar desde la raíz del proyecto:

    python -m src.generar_archivos_app

Requiere haber ejecutado los Cuadernos 1–3. Produce:
- app/referencia_entrenamiento.csv: mínimo, percentiles 1/50/99 y máximo de cada ratio en ENTRENAMIENTO, y la mediana
  por clase de cada variable del modelo (validación de entradas y explicación por cliente; no usa el conjunto de prueba).
- app/ejemplo_clientes.csv: plantilla de carga con 6 empresas del conjunto de prueba con Attr27 informado (sin la clase),
  con los 64 ratios originales, incluido Attr37 tal como viene en los datos.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import RATIOS

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data" / "processed"
APP = RAIZ / "app"

train = pd.read_csv(DATA / "train.csv", index_col="id_original")
ratios_train = [c for c in RATIOS if c in train.columns]
ref = train[ratios_train].describe(percentiles=[0.01, 0.5, 0.99]).T[["min", "1%", "50%", "99%", "max"]]
ref.columns = ["min", "p01", "mediana", "p99", "max"]
# Attr37 no está en train.csv (se reemplazó por su indicador): se toma de la muestra, solo filas de entrenamiento
muestra = pd.read_csv(DATA / "muestra_80_grupo10.csv", index_col="id_original")
a37 = muestra.loc[train.index, "Attr37"]
ref.loc["Attr37"] = [a37.min(), a37.quantile(0.01), a37.median(), a37.quantile(0.99), a37.max()]
# Medianas por clase (entrenamiento) de todas las variables del modelo, para la explicación por cliente
por_clase = (train.drop(columns="class").groupby(train["class"]).median().T
             .rename(columns={0: "med_sanas", 1: "med_quiebras"}))
extra = [v for v in por_clase.index if v not in RATIOS]
ref = ref.join(por_clase, how="outer").loc[RATIOS + extra]
ref.index.name = "variable"
ref.to_csv(APP / "referencia_entrenamiento.csv")

# Plantilla: 3 quiebras y 3 sanas del conjunto de prueba, todas con Attr27 informado (obligatorio en el dashboard)
prueba = pd.read_csv(APP / "prueba_con_puntajes.csv", index_col="id_original")
completas = prueba[prueba["Attr27"].notna()]
rng = np.random.default_rng(10)
ids = (list(rng.choice(completas.index[completas["class"] == 1], 3, replace=False))
       + list(rng.choice(completas.index[completas["class"] == 0], 3, replace=False)))
ejemplo = muestra.loc[ids, RATIOS].copy()
ejemplo.insert(0, "empresa", [f"Cliente {i}" for i in range(1, len(ids) + 1)])
ejemplo.to_csv(APP / "ejemplo_clientes.csv", index=False)
print("Listo:", APP / "referencia_entrenamiento.csv", APP / "ejemplo_clientes.csv")
print(prueba.loc[ids, ["class", "puntaje"]])
