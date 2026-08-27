# WeatherReg — Data Science com Regressão Linear

Projeto acadêmico para prever a **temperatura às 15h** com base em condições meteorológicas observadas às **09h**.

## Alunos

- **Matheus Kitamura** — RM563205
- **Gustavo Barroso** — RM565705
- **Victor Alves** — RM565723
- **João Guida** — RM565244

## Pergunta de pesquisa
> Em que medida as condições meteorológicas observadas às 09h ajudam a explicar e prever a temperatura às 15h em diferentes cidades brasileiras?

## Dados
- Resposta: `temp_15h` (°C), quantitativa contínua.
- Preditores: temperatura, umidade, pressão, precipitação, nuvens e vento às 09h, além de cidade e mês.
- Cidades: São Paulo, Rio de Janeiro, Curitiba e Belo Horizonte.
- Período: 01/01/2022 a 31/12/2025.

## Fonte, licença e atribuição
- Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
- Licença dos dados da API: **CC BY 4.0**
- Licença: https://open-meteo.com/en/license
- Data de documentação desta versão: **26/08/2026**

A atribuição à Open-Meteo deve ser mantida quando os dados forem exibidos.
Os dados históricos são de reanálise/modelados, não medições diretas de uma estação específica.

## Estrutura
```text
weather_regression_cp/
├── .gitignore
├── app.py
├── executar_pipeline.py
├── notebook.ipynb
├── requirements.txt
├── README.md
├── dados/
│   ├── clima_raw.csv
│   └── clima_tratado.csv
├── modelo/
│   ├── modelo_final.joblib
│   ├── metricas.csv
│   ├── metadata.json
│   ├── predicoes_teste.csv
│   └── limites_observados.json
└── src/
    ├── __init__.py
    ├── config.py
    ├── coleta_dados.py
    ├── preparar_dados.py
    └── treinar_modelos.py
```

## Instalação
```bash
pip install -r requirements.txt
```

## Pipeline completo
```bash
python executar_pipeline.py
```
O comando coleta, trata, separa treino/teste cronologicamente, treina os quatro modelos, calcula MAE/RMSE/R² e salva o modelo, métricas, previsões de teste e limites históricos.

## Notebook
Abra `notebook.ipynb` e use **Run All**. Ele inclui:
- formulação e hipóteses;
- origem/licença e dicionário;
- data wrangling e decisões;
- EDA com interpretação escrita;
- baseline, regressão simples, múltipla e polinomial;
- MAE, RMSE e R²;
- interpretação de pelo menos 3 coeficientes;
- curva polinomial;
- real x previsto;
- resíduos, histograma e QQ-Plot;
- maiores erros;
- VIF;
- Durbin-Watson;
- Cook's Distance;
- Breusch-Pagan como apoio à homoscedasticidade;
- duas previsões de exemplo;
- extrapolação;
- conclusão e limitações.

## Streamlit
```bash
streamlit run app.py
```
A aplicação contém formulário, aviso de extrapolação, amostra e estatísticas da base, gráficos exploratórios, métricas, real x previsto, resíduos e maiores erros.

É possível acessar a aplicação de forma online pelo seguinte link:

https://weatherreg-cp.streamlit.app/

## Escolha do modelo
Não é feita apenas pelo maior R². Entre modelos com RMSE até 2% acima do melhor, prefere-se o de menor complexidade.

## Limitações
- associação não implica causalidade;
- uso acadêmico;
- dados de reanálise/modelados;
- apenas quatro cidades;
- extrapolação é menos confiável;
- desempenho futuro pode diferir do teste.
