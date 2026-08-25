import pandas as pd

from src.config import ARQUIVO_RAW, ARQUIVO_TRATADO, PASTA_DADOS


COLUNAS_09H = {
    "temperature_2m": "temp_09h",
    "relative_humidity_2m": "umidade_09h",
    "surface_pressure": "pressao_09h",
    "precipitation": "precipitacao_09h",
    "cloud_cover": "nuvens_09h",
    "wind_speed_10m": "vento_09h",
}

COLUNAS_FINAIS = [
    "data",
    "cidade",
    "temp_09h",
    "umidade_09h",
    "pressao_09h",
    "precipitacao_09h",
    "nuvens_09h",
    "vento_09h",
    "mes",
    "temp_15h",
]


def preparar_dados(df_raw=None, salvar: bool = True) -> pd.DataFrame:
    if df_raw is None:
        if not ARQUIVO_RAW.exists():
            raise FileNotFoundError(
                f"Arquivo bruto não encontrado: {ARQUIVO_RAW}. "
                "Execute primeiro: python src/coleta_dados.py"
            )
        df_raw = pd.read_csv(ARQUIVO_RAW)

    df = df_raw.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    df["data"] = df["time"].dt.date
    df["hora"] = df["time"].dt.hour

    manha = df[df["hora"] == 9].copy()
    tarde = df[df["hora"] == 15].copy()

    manha = manha[
        ["data", "cidade"] + list(COLUNAS_09H.keys())
    ].rename(columns=COLUNAS_09H)

    tarde = tarde[
        ["data", "cidade", "temperature_2m"]
    ].rename(columns={"temperature_2m": "temp_15h"})

    tratado = manha.merge(
        tarde,
        on=["data", "cidade"],
        how="inner",
        validate="one_to_one",
    )

    tratado["data"] = pd.to_datetime(tratado["data"])
    tratado["mes"] = tratado["data"].dt.month

    tratado = tratado[COLUNAS_FINAIS]
    tratado = tratado.drop_duplicates(subset=["data", "cidade"])
    tratado = tratado.sort_values(["data", "cidade"]).reset_index(drop=True)

    tratado = tratado.dropna(subset=COLUNAS_FINAIS[2:]).reset_index(drop=True)

    if salvar:
        PASTA_DADOS.mkdir(parents=True, exist_ok=True)
        tratado.to_csv(ARQUIVO_TRATADO, index=False, encoding="utf-8-sig")
        print(f"Base tratada salva em: {ARQUIVO_TRATADO}")
        print(f"Linhas: {len(tratado):,} | Colunas: {len(tratado.columns)}")

    return tratado


if __name__ == "__main__":
    preparar_dados(salvar=True)
