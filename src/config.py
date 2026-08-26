from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = RAIZ / "dados"
PASTA_MODELO = RAIZ / "modelo"

ARQUIVO_RAW = PASTA_DADOS / "clima_raw.csv"
ARQUIVO_TRATADO = PASTA_DADOS / "clima_tratado.csv"
ARQUIVO_MODELO = PASTA_MODELO / "modelo_final.joblib"
ARQUIVO_METRICAS = PASTA_MODELO / "metricas.csv"
ARQUIVO_METADATA = PASTA_MODELO / "metadata.json"
ARQUIVO_PREDICOES = PASTA_MODELO / "predicoes_teste.csv"
ARQUIVO_LIMITES = PASTA_MODELO / "limites_observados.json"

DATA_INICIO = "2022-01-01"
DATA_FIM = "2025-12-31"

CIDADES = {
    "São Paulo": {"latitude": -23.5505, "longitude": -46.6333},
    "Rio de Janeiro": {"latitude": -22.9068, "longitude": -43.1729},
    "Curitiba": {"latitude": -25.4284, "longitude": -49.2733},
    "Belo Horizonte": {"latitude": -19.9167, "longitude": -43.9345},
}

VARIAVEIS_HORARIAS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
]
