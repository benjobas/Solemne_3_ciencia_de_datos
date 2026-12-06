# Instrucciones de ejecución

## Requisitos

- Python 3.11 o 3.12

## Instalación

Desde la raíz del proyecto:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r app/requirements.txt
```

## Ejecución

```bash
streamlit run app/app.py
```

Abra la dirección mostrada por Streamlit en el navegador.
