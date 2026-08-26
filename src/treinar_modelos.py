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
    ARQUIVO_LIMITES, ARQUIVO_METADATA, ARQUIVO_METRICAS,
    ARQUIVO_MODELO, ARQUIVO_PREDICOES, ARQUIVO_TRATADO, PASTA_MODELO,
)

ALVO = "temp_15h"
FEATURES_SIMPLES = ["temp_09h"]
FEATURES_MULTIPLAS = [
    "temp_09h", "umidade_09h", "pressao_09h", "precipitacao_09h",
    "nuvens_09h", "vento_09h", "cidade", "mes",
]
NUMERICAS = [
    "temp_09h", "umidade_09h", "pressao_09h",
    "precipitacao_09h", "nuvens_09h", "vento_09h",
]
CATEGORICAS = ["cidade", "mes"]


def dividir_temporalmente(df: pd.DataFrame, proporcao_treino: float = 0.70):
    dados = df.copy()
    dados["data"] = pd.to_datetime(dados["data"])
    dados = dados.sort_values(["data", "cidade"]).reset_index(drop=True)
    datas_unicas = np.sort(dados["data"].dt.normalize().unique())
    corte = max(1, int(len(datas_unicas) * proporcao_treino))
    datas_treino = set(datas_unicas[:corte])
    treino = dados[dados["data"].dt.normalize().isin(datas_treino)].copy()
    teste = dados[~dados["data"].dt.normalize().isin(datas_treino)].copy()
    return treino, teste


def construir_modelos():
    preprocessador_multiplo = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("scaler", StandardScaler())]), NUMERICAS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAS),
        ],
        remainder="drop",
    )
    return {
        "Baseline": {"modelo": DummyRegressor(strategy="mean"), "features": FEATURES_SIMPLES},
        "Regressão linear simples": {"modelo": LinearRegression(), "features": FEATURES_SIMPLES},
        "Regressão linear múltipla": {
            "modelo": Pipeline(steps=[("preprocessamento", preprocessador_multiplo), ("regressao", LinearRegression())]),
            "features": FEATURES_MULTIPLAS,
        },
        "Regressão polinomial grau 2": {
            "modelo": Pipeline(steps=[("polynomial", PolynomialFeatures(degree=2, include_bias=False)), ("regressao", LinearRegression())]),
            "features": FEATURES_SIMPLES,
        },
    }


def calcular_metricas(y_real, y_previsto):
    return {
        "MAE": float(mean_absolute_error(y_real, y_previsto)),
        "RMSE": float(np.sqrt(mean_squared_error(y_real, y_previsto))),
        "R2": float(r2_score(y_real, y_previsto)),
    }


def treinar_e_avaliar(df: pd.DataFrame):
    treino, teste = dividir_temporalmente(df)
    resultados, previsoes, ajustados = [], {}, {}
    y_train, y_test = treino[ALVO], teste[ALVO]
    for nome, config in construir_modelos().items():
        features = config["features"]
        modelo = clone(config["modelo"])
        modelo.fit(treino[features], y_train)
        y_pred = modelo.predict(teste[features])
        resultados.append({"Modelo": nome, **calcular_metricas(y_test, y_pred)})
        previsoes[nome] = y_pred
        ajustados[nome] = {"modelo": modelo, "features": features}
    return {
        "treino": treino,
        "teste": teste,
        "metricas": pd.DataFrame(resultados).sort_values("RMSE").reset_index(drop=True),
        "previsoes": previsoes,
        "ajustados": ajustados,
    }


def escolher_modelo(metricas: pd.DataFrame) -> str:
    candidatos = metricas[metricas["Modelo"] != "Baseline"].copy()
    limite = candidatos["RMSE"].min() * 1.02
    equivalentes = candidatos[candidatos["RMSE"] <= limite]["Modelo"].tolist()
    for nome in ["Regressão linear simples", "Regressão linear múltipla", "Regressão polinomial grau 2"]:
        if nome in equivalentes:
            return nome
    return candidatos.sort_values("RMSE").iloc[0]["Modelo"]


def _salvar_predicoes_teste(avaliacao: dict, nome_final: str):
    teste = avaliacao["teste"].copy()
    saida = teste[["data", "cidade", "temp_09h", "umidade_09h", "pressao_09h", "precipitacao_09h", "nuvens_09h", "vento_09h", "mes", ALVO]].copy()
    saida["previsto"] = np.asarray(avaliacao["previsoes"][nome_final])
    saida["residuo"] = saida[ALVO] - saida["previsto"]
    saida["erro_absoluto"] = saida["residuo"].abs()
    saida.to_csv(ARQUIVO_PREDICOES, index=False, encoding="utf-8-sig")


def _salvar_limites_observados(df: pd.DataFrame):
    limites = {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in NUMERICAS}
    limites["cidade"] = sorted(df["cidade"].astype(str).unique().tolist())
    limites["mes"] = sorted(int(x) for x in df["mes"].unique().tolist())
    with open(ARQUIVO_LIMITES, "w", encoding="utf-8") as f:
        json.dump(limites, f, ensure_ascii=False, indent=2)


def salvar_modelo_final(df: pd.DataFrame, avaliacao: dict):
    nome_final = escolher_modelo(avaliacao["metricas"])
    config = construir_modelos()[nome_final]
    modelo_final = clone(config["modelo"])
    features = config["features"]
    modelo_final.fit(df[features], df[ALVO])
    PASTA_MODELO.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": modelo_final, "nome": nome_final, "features": features, "alvo": ALVO}, ARQUIVO_MODELO)
    avaliacao["metricas"].to_csv(ARQUIVO_METRICAS, index=False, encoding="utf-8-sig")
    _salvar_predicoes_teste(avaliacao, nome_final)
    _salvar_limites_observados(df)
    linha = avaliacao["metricas"][avaliacao["metricas"]["Modelo"] == nome_final].iloc[0]
    metadata = {
        "modelo_final": nome_final,
        "features": features,
        "alvo": ALVO,
        "criterio_escolha": "Menor complexidade entre modelos com RMSE até 2% acima do melhor RMSE.",
        "MAE_teste": float(linha["MAE"]), "RMSE_teste": float(linha["RMSE"]), "R2_teste": float(linha["R2"]),
        "data_inicio_base": str(pd.to_datetime(df["data"]).min().date()),
        "data_fim_base": str(pd.to_datetime(df["data"]).max().date()),
        "linhas_base": int(len(df)),
        "observacao": "As métricas são do teste cronológico. O modelo final é reajustado na base completa somente após a avaliação.",
    }
    with open(ARQUIVO_METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Modelo final: {nome_final}")
    print(f"Modelo salvo em: {ARQUIVO_MODELO}")
    print(f"Métricas salvas em: {ARQUIVO_METRICAS}")
    print(f"Predições de teste salvas em: {ARQUIVO_PREDICOES}")
    print(f"Limites observados salvos em: {ARQUIVO_LIMITES}")
    return nome_final


def executar_treinamento():
    if not ARQUIVO_TRATADO.exists():
        raise FileNotFoundError(f"Base tratada não encontrada: {ARQUIVO_TRATADO}. Execute primeiro: python src/preparar_dados.py")
    df = pd.read_csv(ARQUIVO_TRATADO, parse_dates=["data"])
    avaliacao = treinar_e_avaliar(df)
    print("\nComparação dos modelos:")
    print(avaliacao["metricas"].to_string(index=False))
    salvar_modelo_final(df, avaliacao)
    return avaliacao


if __name__ == "__main__":
    executar_treinamento()
