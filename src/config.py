"""Rutas y constantes compartidas del proyecto."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"
DATA_EXTERNAL = RAIZ / "data" / "external"
MODELS = RAIZ / "models"
RESULTS = RAIZ / "results"

DATASET_PQRS = DATA_RAW / "pqrs_salud_sintetico.csv"
REGISTROS_NUEVOS = DATA_RAW / "registros_nuevos.csv"   # agregados con #nuevo o cargue masivo
TEST_EXTERNO = DATA_RAW / "pqrs_test_externo.csv"
GLOSARIO = DATA_RAW / "glosario_salud_esp_way.csv"
GLOSARIO_AMPLIADO = DATA_RAW / "glosario_way_esp_ampliado.csv"   # generado por src/glosario_wayuu.py
MODELO = MODELS / "modelo_pqrs_m3.joblib"

SEED = 42
CLASES = ["Peticion", "Queja", "Reclamo", "Sugerencia", "Otro"]

# Hiperparámetros elegidos con `python -m src.ajustar` sobre el dataset actual
# (GridSearchCV con GroupKFold por plantilla, solo en train; ver results/experimentos.csv)
HP_M1 = {"C": 10, "ngram_range": (1, 1)}
HP_M2 = {"alpha": 0.3}
HP_M3 = {"C": 0.1, "char_rng": (3, 5), "usar_meta": True}

# El umbral τ de la regla R2 no se fija aquí: `python -m src.entrenar` lo elige en validación
# (menor τ con accuracy >= 90 % en lo que el modelo decide solo) y lo guarda junto al modelo.
