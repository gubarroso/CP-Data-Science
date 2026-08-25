import joblib
import pandas as pd
import streamlit as st

from src.config import ARQUIVO_METRICAS, ARQUIVO_MODELO

st.set_page_config(
    page_title="WeatherReg",
    page_icon="🌤️",
    layout="wide",
)

st.title("🌤️ WeatherReg")
st.caption(
    "Previsão da temperatura às 15h a partir das condições meteorológicas observadas às 09h."
)

if not ARQUIVO_MODELO.exists():
    st.error(
        "O modelo ainda não foi gerado. No terminal do PyCharm, execute: "
        "`python executar_pipeline.py`"
    )
    st.stop()

bundle = joblib.load(ARQUIVO_MODELO)
modelo = bundle["modelo"]
features = bundle["features"]
nome_modelo = bundle["nome"]

aba_previsao, aba_desempenho, aba_sobre = st.tabs(
    ["🌡️ Previsão", "📊 Desempenho", "ℹ️ Sobre"]
)

with aba_previsao:
    st.subheader("Nova previsão")
    st.write(
        "Informe valores observados aproximadamente às **09h**. "
        "A saída é uma estimativa da temperatura às **15h**."
    )

    col1, col2 = st.columns(2)

    with col1:
        cidade = st.selectbox(
            "Cidade",
            ["São Paulo", "Rio de Janeiro", "Curitiba", "Belo Horizonte"],
        )
        temp_09h = st.number_input(
            "Temperatura às 09h (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=22.0,
            step=0.1,
        )
        umidade_09h = st.number_input(
            "Umidade relativa às 09h (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=1.0,
        )
        pressao_09h = st.number_input(
            "Pressão de superfície às 09h (hPa)",
            min_value=800.0,
            max_value=1100.0,
            value=950.0,
            step=0.1,
        )

    with col2:
        precipitacao_09h = st.number_input(
            "Precipitação da hora anterior (mm)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
        )
        nuvens_09h = st.number_input(
            "Cobertura de nuvens às 09h (%)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=1.0,
        )
        vento_09h = st.number_input(
            "Velocidade do vento às 09h (km/h)",
            min_value=0.0,
            max_value=150.0,
            value=10.0,
            step=0.1,
        )
        mes = st.selectbox(
            "Mês",
            list(range(1, 13)),
            format_func=lambda x: {
                1: "Janeiro",
                2: "Fevereiro",
                3: "Março",
                4: "Abril",
                5: "Maio",
                6: "Junho",
                7: "Julho",
                8: "Agosto",
                9: "Setembro",
                10: "Outubro",
                11: "Novembro",
                12: "Dezembro",
            }[x],
        )

    entrada = pd.DataFrame(
        [
            {
                "temp_09h": temp_09h,
                "umidade_09h": umidade_09h,
                "pressao_09h": pressao_09h,
                "precipitacao_09h": precipitacao_09h,
                "nuvens_09h": nuvens_09h,
                "vento_09h": vento_09h,
                "cidade": cidade,
                "mes": mes,
            }
        ]
    )

    if st.button("Prever temperatura", type="primary", use_container_width=True):
        previsao = float(modelo.predict(entrada[features])[0])
        st.metric("Temperatura prevista às 15h", f"{previsao:.1f} °C")
        st.caption(f"Modelo utilizado: {nome_modelo}")

with aba_desempenho:
    st.subheader("Comparação dos modelos")

    if ARQUIVO_METRICAS.exists():
        metricas = pd.read_csv(ARQUIVO_METRICAS)
        st.dataframe(
            metricas.style.format(
                {
                    "MAE": "{:.3f}",
                    "RMSE": "{:.3f}",
                    "R2": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

        st.markdown(
            '''
**Como interpretar:**
- **MAE:** erro absoluto médio em °C; menor é melhor.
- **RMSE:** penaliza mais os erros grandes; menor é melhor.
- **R²:** proporção da variação explicada pelo modelo; maior tende a ser melhor,
  mas não deve ser usado sozinho.
'''
        )
    else:
        st.info("O arquivo de métricas ainda não foi gerado.")

with aba_sobre:
    st.subheader("Sobre o projeto")
    st.markdown(
        f'''
Este projeto acadêmico investiga a pergunta:

> **Em que medida as condições meteorológicas observadas às 09h ajudam a
> explicar e prever a temperatura às 15h em cidades brasileiras?**

**Variável resposta:** temperatura às 15h (°C).

**Cidades:** São Paulo, Rio de Janeiro, Curitiba e Belo Horizonte.

**Fonte:** Open-Meteo Historical Weather API.

**Modelo implantado:** {nome_modelo}.

A aplicação tem finalidade acadêmica e não substitui serviços profissionais
de previsão meteorológica.
'''
    )
