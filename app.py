import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    ARQUIVO_LIMITES, ARQUIVO_METADATA, ARQUIVO_METRICAS,
    ARQUIVO_MODELO, ARQUIVO_PREDICOES, ARQUIVO_TRATADO,
)

st.set_page_config(page_title="WeatherReg", page_icon="🌤️", layout="wide")

@st.cache_data
def carregar_base(): return pd.read_csv(ARQUIVO_TRATADO, parse_dates=["data"])
@st.cache_data
def carregar_metricas(): return pd.read_csv(ARQUIVO_METRICAS)
@st.cache_data
def carregar_predicoes(): return pd.read_csv(ARQUIVO_PREDICOES, parse_dates=["data"])
@st.cache_data
def carregar_json(caminho):
    with open(caminho, "r", encoding="utf-8") as f: return json.load(f)
@st.cache_resource
def carregar_modelo(): return joblib.load(ARQUIVO_MODELO)

necessarios = [ARQUIVO_TRATADO, ARQUIVO_MODELO, ARQUIVO_METRICAS, ARQUIVO_PREDICOES, ARQUIVO_LIMITES, ARQUIVO_METADATA]
faltantes = [str(p) for p in necessarios if not p.exists()]

st.title("🌤️ WeatherReg")
st.caption("Regressão para estimar a temperatura às 15h a partir das condições meteorológicas observadas às 09h.")
if faltantes:
    st.error("Execute `python executar_pipeline.py` antes de abrir a aplicação.")
    with st.expander("Arquivos não encontrados"):
        for item in faltantes: st.code(item)
    st.stop()

df = carregar_base(); metricas = carregar_metricas(); predicoes = carregar_predicoes()
limites = carregar_json(ARQUIVO_LIMITES); metadata = carregar_json(ARQUIVO_METADATA); bundle = carregar_modelo()
modelo, features, nome_modelo = bundle["modelo"], bundle["features"], bundle["nome"]

aba_previsao, aba_exploracao, aba_modelo, aba_diag, aba_sobre = st.tabs(["🌡️ Previsão", "📊 Exploração", "🤖 Modelo", "📉 Diagnóstico", "ℹ️ Sobre"])

with aba_previsao:
    st.subheader("Nova previsão")
    st.write("Informe condições observadas aproximadamente às **09h**. A saída é uma estimativa da temperatura às **15h**.")
    c1, c2 = st.columns(2)
    with c1:
        cidade = st.selectbox("Cidade", limites["cidade"])
        temp_09h = st.number_input("Temperatura às 09h (°C)", -30.0, 60.0, float(round(df["temp_09h"].median(), 1)), 0.1)
        umidade_09h = st.number_input("Umidade relativa às 09h (%)", 0.0, 100.0, float(round(df["umidade_09h"].median(), 1)), 1.0)
        pressao_09h = st.number_input("Pressão de superfície às 09h (hPa)", 700.0, 1150.0, float(round(df["pressao_09h"].median(), 1)), 0.1)
    with c2:
        precipitacao_09h = st.number_input("Precipitação da hora precedente (mm)", 0.0, 200.0, float(round(df["precipitacao_09h"].median(), 1)), 0.1)
        nuvens_09h = st.number_input("Cobertura de nuvens às 09h (%)", 0.0, 100.0, float(round(df["nuvens_09h"].median(), 1)), 1.0)
        vento_09h = st.number_input("Velocidade do vento às 09h (km/h)", 0.0, 200.0, float(round(df["vento_09h"].median(), 1)), 0.1)
        nomes_meses = {1:"Janeiro",2:"Fevereiro",3:"Março",4:"Abril",5:"Maio",6:"Junho",7:"Julho",8:"Agosto",9:"Setembro",10:"Outubro",11:"Novembro",12:"Dezembro"}
        mes = st.selectbox("Mês", limites["mes"], format_func=lambda x: nomes_meses[int(x)])
    entrada_dict = {"temp_09h":temp_09h,"umidade_09h":umidade_09h,"pressao_09h":pressao_09h,"precipitacao_09h":precipitacao_09h,"nuvens_09h":nuvens_09h,"vento_09h":vento_09h,"cidade":cidade,"mes":int(mes)}
    entrada = pd.DataFrame([entrada_dict])
    if st.button("Prever temperatura", type="primary", use_container_width=True):
        extrap = []
        for coluna in ["temp_09h","umidade_09h","pressao_09h","precipitacao_09h","nuvens_09h","vento_09h"]:
            valor, minimo, maximo = float(entrada_dict[coluna]), float(limites[coluna]["min"]), float(limites[coluna]["max"])
            if valor < minimo or valor > maximo: extrap.append(f"`{coluna}` = {valor:.2f}; intervalo observado: {minimo:.2f} a {maximo:.2f}")
        previsao = float(modelo.predict(entrada[features])[0])
        st.metric("Temperatura prevista às 15h", f"{previsao:.1f} °C")
        st.caption(f"Modelo utilizado: {nome_modelo}")
        if extrap:
            st.warning("Pelo menos uma entrada está fora do intervalo observado. A previsão envolve **extrapolação** e deve ser interpretada com maior cautela.")
            for aviso in extrap: st.write("•", aviso)
        else: st.success("Todas as entradas numéricas estão dentro dos intervalos observados na base histórica.")
    with st.expander("Intervalos observados na base"):
        tabela = [{"Variável":c,"Mínimo":limites[c]["min"],"Máximo":limites[c]["max"]} for c in ["temp_09h","umidade_09h","pressao_09h","precipitacao_09h","nuvens_09h","vento_09h"]]
        st.dataframe(pd.DataFrame(tabela), use_container_width=True, hide_index=True)

with aba_exploracao:
    st.subheader("Exploração dos dados")
    c1,c2,c3 = st.columns(3)
    c1.metric("Observações", f"{len(df):,}".replace(",",".")); c2.metric("Temperatura média às 15h", f"{df['temp_15h'].mean():.2f} °C"); c3.metric("Cidades", df["cidade"].nunique())
    st.markdown("#### Amostra da base"); st.dataframe(df.head(20), use_container_width=True)
    numericas = ["temp_09h","umidade_09h","pressao_09h","precipitacao_09h","nuvens_09h","vento_09h","temp_15h"]
    st.markdown("#### Estatísticas descritivas"); st.dataframe(df[numericas].describe().T, use_container_width=True)
    st.markdown("#### Distribuição da temperatura às 15h")
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.hist(df["temp_15h"],bins=30,edgecolor="black"); ax.set(xlabel="Temperatura às 15h (°C)",ylabel="Frequência",title="Distribuição da variável resposta"); st.pyplot(fig)
    st.write(f"Média: **{df['temp_15h'].mean():.2f} °C**; mediana: **{df['temp_15h'].median():.2f} °C**.")
    st.markdown("#### Temperatura às 09h x temperatura às 15h")
    corr=df["temp_09h"].corr(df["temp_15h"]); fig,ax=plt.subplots(figsize=(8,4.5)); ax.scatter(df["temp_09h"],df["temp_15h"],alpha=.25); ax.set(xlabel="Temperatura às 09h (°C)",ylabel="Temperatura às 15h (°C)",title="Temperatura às 09h x temperatura às 15h"); st.pyplot(fig); st.write(f"Correlação de Pearson: **{corr:.3f}**.")
    st.markdown("#### Temperatura às 15h por cidade")
    cidades=sorted(df["cidade"].unique()); dados_box=[df.loc[df["cidade"]==c,"temp_15h"] for c in cidades]; fig,ax=plt.subplots(figsize=(9,4.5)); ax.boxplot(dados_box,tick_labels=cidades); ax.set(ylabel="Temperatura às 15h (°C)",title="Temperatura às 15h por cidade"); ax.tick_params(axis="x",rotation=15); st.pyplot(fig)
    med=df.groupby("cidade")["temp_15h"].median().sort_values(); st.write(f"Menor mediana: **{med.index[0]} ({med.iloc[0]:.2f} °C)**. Maior: **{med.index[-1]} ({med.iloc[-1]:.2f} °C)**.")

with aba_modelo:
    st.subheader("Avaliação dos modelos")
    lf=metricas[metricas["Modelo"]==nome_modelo].iloc[0]; c1,c2,c3=st.columns(3); c1.metric("MAE",f"{lf['MAE']:.3f} °C"); c2.metric("RMSE",f"{lf['RMSE']:.3f} °C"); c3.metric("R²",f"{lf['R2']:.3f}")
    st.caption("Métricas calculadas no conjunto de teste cronológico.")
    st.dataframe(metricas.style.format({"MAE":"{:.3f}","RMSE":"{:.3f}","R2":"{:.3f}"}),use_container_width=True,hide_index=True)
    st.markdown("- **MAE:** erro absoluto médio.\n- **RMSE:** penaliza mais os erros grandes.\n- **R²:** variação explicada; não deve ser usado sozinho.")
    st.markdown("#### Valores reais x previstos")
    real,prev=predicoes["temp_15h"].to_numpy(),predicoes["previsto"].to_numpy(); fig,ax=plt.subplots(figsize=(6.5,5.5)); ax.scatter(real,prev,alpha=.35); mi,ma=min(real.min(),prev.min()),max(real.max(),prev.max()); ax.plot([mi,ma],[mi,ma],linestyle="--"); ax.set(xlabel="Temperatura real às 15h (°C)",ylabel="Temperatura prevista às 15h (°C)",title=f"Real x Previsto — {nome_modelo}"); st.pyplot(fig)

with aba_diag:
    st.subheader("Diagnóstico do modelo final")
    st.markdown("#### Resíduos x valores previstos"); fig,ax=plt.subplots(figsize=(8,4.5)); ax.scatter(predicoes["previsto"],predicoes["residuo"],alpha=.35); ax.axhline(0,linestyle="--"); ax.set(xlabel="Valor previsto (°C)",ylabel="Resíduo (real - previsto)",title="Resíduos x valores previstos"); st.pyplot(fig)
    st.markdown("#### Distribuição dos resíduos"); fig,ax=plt.subplots(figsize=(8,4.5)); ax.hist(predicoes["residuo"],bins=30,edgecolor="black"); ax.set(xlabel="Resíduo (°C)",ylabel="Frequência",title="Distribuição dos resíduos"); st.pyplot(fig)
    st.markdown("#### Maiores erros no conjunto de teste"); maiores=predicoes.sort_values("erro_absoluto",ascending=False).head(10)[["data","cidade","temp_15h","previsto","erro_absoluto"]].rename(columns={"temp_15h":"real"}); st.dataframe(maiores.style.format({"real":"{:.2f}","previsto":"{:.2f}","erro_absoluto":"{:.2f}"}),use_container_width=True,hide_index=True)

with aba_sobre:
    st.subheader("Sobre o projeto")
    st.markdown(f"""
### Pergunta de pesquisa
> **Em que medida as condições meteorológicas observadas às 09h ajudam a explicar e prever a temperatura às 15h em diferentes cidades brasileiras?**

**Variável resposta:** `temp_15h`, em °C.  
**Cidades:** São Paulo, Rio de Janeiro, Curitiba e Belo Horizonte.  
**Período:** {metadata['data_inicio_base']} a {metadata['data_fim_base']}.  
**Modelo final:** {nome_modelo}.

### Fonte e licença
Dados históricos obtidos pela **Open-Meteo Historical Weather API**.  
[Weather data by Open-Meteo.com](https://open-meteo.com/)  
Dados da API: **CC BY 4.0**, com atribuição.

### Limitações
- Associação não implica causalidade.
- Uso acadêmico; não substitui previsão meteorológica operacional.
- Entradas fora da faixa histórica são extrapolações.
- Eventos locais podem não ser totalmente capturados.
- O erro de teste não garante desempenho idêntico no futuro.
""")
