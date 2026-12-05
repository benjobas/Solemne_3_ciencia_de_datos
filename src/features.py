"""Transformaciones fila a fila compartidas por los cuadernos y el dashboard (Grupo 10).

Ninguna función se "ajusta" con datos: todas calculan columnas a partir de la misma fila,
por lo que pueden aplicarse antes de partir en entrenamiento/prueba sin fuga de información.
"""
import numpy as np
import pandas as pd

RATIOS = [f"Attr{i}" for i in range(1, 65)]
EXCLUIDAS = ["Attr37"]  # 43 % de faltantes; se reemplaza por un indicador de faltante
BASE = [c for c in RATIOS if c not in EXCLUIDAS] + ["attr37_faltante"]
NUEVAS = ["z_altman", "patrimonio_negativo", "n_alertas_nia570", "sint_zieba"]


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Reemplaza Attr37 por un indicador de faltante (requisito 3.2)."""
    out = df.copy()
    out["attr37_faltante"] = out["Attr37"].isna().astype(int)
    return out.drop(columns=EXCLUIDAS)


def agregar_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Variables nuevas propuestas con IA (requisito 3.4).

    - z_altman: Z' de Altman (1983) para empresas privadas, con sus 5 ratios disponibles en el dataset:
      0,717·capital de trabajo/activos (Attr3) + 0,847·utilidades retenidas/activos (Attr6)
      + 3,107·EBIT/activos (Attr7) + 0,420·patrimonio/pasivos (Attr8) + 0,998·ventas/activos (Attr9).
    - patrimonio_negativo: 1 si patrimonio/activos (Attr10) < 0 (NIA 570: posición de pasivos netos).
    - n_alertas_nia570: cuántas de 3 alertas de la NIA 570 se cumplen: patrimonio negativo,
      pérdida neta (Attr1 < 0) y pasivo corriente neto (liquidez corriente Attr4 < 1).
    - sint_zieba: (Attr22·Attr25) + Attr27, la variable sintética más popular del 3.er modelo
      en Zięba et al. (2016, Tabla 5).
    """
    out = df.copy()
    out["z_altman"] = (0.717 * out["Attr3"] + 0.847 * out["Attr6"] + 3.107 * out["Attr7"]
                       + 0.420 * out["Attr8"] + 0.998 * out["Attr9"])
    out["patrimonio_negativo"] = (out["Attr10"] < 0).astype(int)
    out["n_alertas_nia570"] = ((out["Attr10"] < 0).astype(int) + (out["Attr1"] < 0).astype(int)
                               + (out["Attr4"] < 1).astype(int))
    out["sint_zieba"] = out["Attr22"] * out["Attr25"] + out["Attr27"]
    return out


def log_signo(X):
    """sign(x)·log(1+|x|): comprime los ratios extremos conservando el signo (usado para PCA)."""
    return np.sign(X) * np.log1p(np.abs(X))
