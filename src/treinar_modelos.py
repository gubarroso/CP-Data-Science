import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.config import (
    ARQUIVO_METADATA,
    ARQUIVO_METRICAS,
    ARQUIVO_MODELO,
    ARQUIVO_TRATADO,
    PASTA_MODELO,
)


ALVO = "temp_15h"

FEATURES_SIMPLES = ["temp_09h"]

FEATURES_MULTIPLAS = [
    "temp_09h",
    "umidade_09h",
    "pressao_09h",
    "precipitacao_09h",
    "nuvens_09h",
    "vento_09h",
    "cidade",
    "mes",
]

NUMERICAS = [
    "temp_09h",
    "umidade_09h",
    "pressao_09h",
    "precipitacao_09h",
    "nuvens_09h",
    "vento_09h",
]

CATEGORICAS = ["cidade", "mes"]


def dividir_temporalmente(df: pd.DataFrame, proporcao_treino: float = 0.70):
    dados = df.copy()
    dados["data"] = pd.to_datetime(dados["data"])

    datas_unicas = np.sort(dados["data"].dt.normalize().unique())
    corte = max(1, int(len(datas_unicas) * proporcao_treino))
    datas_treino = set(datas_unicas[:corte])

    treino = dados[dados["data"].dt.normalize().isin(datas_treino)].copy()
    teste = dados[~dados["data"].dt.normalize().isin(datas_treino)].copy()

    return treino, teste


def construir_modelos():
    preprocessador_multiplo = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAS,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                CATEGORICAS,
            ),
        ],
        remainder="drop",
    )

    modelos = {
        "Baseline": {
            "modelo": DummyRegressor(strategy="mean"),
            "features": FEATURES_SIMPLES,
        },
        "Regressão linear simples": {
            "modelo": LinearRegression(),
            "features": FEATURES_SIMPLES,
        },
        "Regressão linear múltipla": {
            "modelo": Pipeline(
                steps=[
                    ("preprocessamento", preprocessador_multiplo),
                    ("regressao", LinearRegression()),
                ]
            ),
            "features": FEATURES_MULTIPLAS,
        },
        "Regressão polinomial grau 2": {
            "modelo": Pipeline(
                steps=[
                    ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
                    ("regressao", LinearRegression()),
                ]
            ),
            "features": FEATURES_SIMPLES,
        },
    }
    return modelos


def calcular_metricas(y_real, y_previsto):
    mae = mean_absolute_error(y_real, y_previsto)
    rmse = float(np.sqrt(mean_squared_error(y_real, y_previsto)))
    r2 = r2_score(y_real, y_previsto)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}


def treinar_e_avaliar(df: pd.DataFrame):
    treino, teste = dividir_temporalmente(df)

    modelos = construir_modelos()
    resultados = []
    previsoes = {}
    ajustados = {}

    y_train = treino[ALVO]
    y_test = teste[ALVO]

    for nome, config in modelos.items():
        features = config["features"]
        modelo = clone(config["modelo"])

        modelo.fit(treino[features], y_train)
        y_pred = modelo.predict(teste[features])

        metricas = calcular_metricas(y_test, y_pred)
        resultados.append({"Modelo": nome, **metricas})
        previsoes[nome] = y_pred
        ajustados[nome] = {
            "modelo": modelo,
            "features": features,
        }

    df_metricas = pd.DataFrame(resultados).sort_values("RMSE").reset_index(drop=True)
    return {
        "treino": treino,
        "teste": teste,
        "metricas": df_metricas,
        "previsoes": previsoes,
        "ajustados": ajustados,
    }


def escolher_modelo(metricas: pd.DataFrame) -> str:
    # Critério de parcimônia:
    # 1) ignora o baseline como candidato de implantação;
    # 2) encontra o menor RMSE;
    # 3) considera equivalentes modelos com RMSE até 2% acima do melhor;
    # 4) entre os equivalentes, prefere o modelo menos complexo.
    candidatos = metricas[metricas["Modelo"] != "Baseline"].copy()
    menor_rmse = candidatos["RMSE"].min()
    limite = menor_rmse * 1.02
    equivalentes = candidatos[candidatos["RMSE"] <= limite]["Modelo"].tolist()

    ordem_parcimonia = [
        "Regressão linear simples",
        "Regressão linear múltipla",
        "Regressão polinomial grau 2",
    ]

    for nome in ordem_parcimonia:
        if nome in equivalentes:
            return nome

    return candidatos.sort_values("RMSE").iloc[0]["Modelo"]


def salvar_modelo_final(df: pd.DataFrame, avaliacao: dict):
    nome_final = escolher_modelo(avaliacao["metricas"])
    modelos = construir_modelos()
    config = modelos[nome_final]

    modelo_final = clone(config["modelo"])
    features = config["features"]
    modelo_final.fit(df[features], df[ALVO])

    PASTA_MODELO.mkdir(parents=True, exist_ok=True)

    bundle = {
        "modelo": modelo_final,
        "nome": nome_final,
        "features": features,
        "alvo": ALVO,
    }
    joblib.dump(bundle, ARQUIVO_MODELO)
    avaliacao["metricas"].to_csv(ARQUIVO_METRICAS, index=False, encoding="utf-8-sig")

    linha_final = avaliacao["metricas"][
        avaliacao["metricas"]["Modelo"] == nome_final
    ].iloc[0]

    metadata = {
        "modelo_final": nome_final,
        "features": features,
        "alvo": ALVO,
        "criterio_escolha": (
            "Menor complexidade entre modelos com RMSE até 2% acima do melhor RMSE."
        ),
        "MAE_teste": float(linha_final["MAE"]),
        "RMSE_teste": float(linha_final["RMSE"]),
        "R2_teste": float(linha_final["R2"]),
        "data_inicio_base": str(pd.to_datetime(df["data"]).min().date()),
        "data_fim_base": str(pd.to_datetime(df["data"]).max().date()),
        "linhas_base": int(len(df)),
    }

    with open(ARQUIVO_METADATA, "w", encoding="utf-8") as arquivo:
        json.dump(metadata, arquivo, ensure_ascii=False, indent=2)

    print(f"Modelo final: {nome_final}")
    print(f"Modelo salvo em: {ARQUIVO_MODELO}")
    print(f"Métricas salvas em: {ARQUIVO_METRICAS}")
    return nome_final


def executar_treinamento():
    if not ARQUIVO_TRATADO.exists():
        raise FileNotFoundError(
            f"Base tratada não encontrada: {ARQUIVO_TRATADO}. "
            "Execute primeiro: python src/preparar_dados.py"
        )

    df = pd.read_csv(ARQUIVO_TRATADO, parse_dates=["data"])
    avaliacao = treinar_e_avaliar(df)

    print("\nComparação dos modelos:")
    print(avaliacao["metricas"].to_string(index=False))

    salvar_modelo_final(df, avaliacao)
    return avaliacao


if __name__ == "__main__":
    executar_treinamento()
