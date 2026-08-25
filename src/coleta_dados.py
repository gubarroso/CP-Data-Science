import time
import requests
import pandas as pd

from src.config import (
    ARQUIVO_RAW,
    CIDADES,
    DATA_FIM,
    DATA_INICIO,
    PASTA_DADOS,
    VARIAVEIS_HORARIAS,
)

URL_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def buscar_dados_cidade(nome_cidade: str, latitude: float, longitude: float) -> pd.DataFrame:
    parametros = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": DATA_INICIO,
        "end_date": DATA_FIM,
        "hourly": ",".join(VARIAVEIS_HORARIAS),
        "timezone": "America/Sao_Paulo",
    }

    print(f"Buscando dados de {nome_cidade}...")

    resposta = requests.get(URL_ARCHIVE, params=parametros, timeout=120)
    resposta.raise_for_status()
    dados = resposta.json()

    if "hourly" not in dados:
        raise RuntimeError(f"Resposta inesperada da API para {nome_cidade}: {dados}")

    df = pd.DataFrame(dados["hourly"])
    df["cidade"] = nome_cidade
    df["latitude"] = latitude
    df["longitude"] = longitude
    return df


def coletar_dados(salvar: bool = True) -> pd.DataFrame:
    dataframes = []

    for indice, (cidade, coordenadas) in enumerate(CIDADES.items(), start=1):
        df_cidade = buscar_dados_cidade(
            nome_cidade=cidade,
            latitude=coordenadas["latitude"],
            longitude=coordenadas["longitude"],
        )
        dataframes.append(df_cidade)

        if indice < len(CIDADES):
            time.sleep(1)

    df_final = pd.concat(dataframes, ignore_index=True)

    if salvar:
        PASTA_DADOS.mkdir(parents=True, exist_ok=True)
        df_final.to_csv(ARQUIVO_RAW, index=False, encoding="utf-8-sig")
        print(f"Base bruta salva em: {ARQUIVO_RAW}")
        print(f"Linhas: {len(df_final):,} | Colunas: {len(df_final.columns)}")

    return df_final


if __name__ == "__main__":
    coletar_dados(salvar=True)
