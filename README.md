# WeatherReg — Data Science com Regressão Linear

Projeto acadêmico de Data Science para prever a **temperatura às 15h** com base
em condições meteorológicas observadas às **09h**.

## Pergunta de pesquisa

> Em que medida as condições meteorológicas observadas às 09h ajudam a explicar
> e prever a temperatura às 15h em diferentes cidades brasileiras?

## Variável resposta

- `temp_15h`: temperatura do ar às 15h, em °C.

## Variáveis explicativas

- `temp_09h`: temperatura às 09h, em °C;
- `umidade_09h`: umidade relativa às 09h, em %;
- `pressao_09h`: pressão de superfície às 09h, em hPa;
- `precipitacao_09h`: precipitação da hora anterior, em mm;
- `nuvens_09h`: cobertura total de nuvens às 09h, em %;
- `vento_09h`: velocidade do vento a 10 m às 09h, em km/h;
- `cidade`: cidade observada;
- `mes`: mês da observação.

## Cidades

- São Paulo
- Rio de Janeiro
- Curitiba
- Belo Horizonte

## Período

01/01/2022 a 31/12/2025.

## Fonte dos dados

Open-Meteo Historical Weather API:
https://open-meteo.com/en/docs/historical-weather-api

Os dados históricos são solicitados em horário local
(`America/Sao_Paulo`) para que 09h e 15h tenham interpretação consistente.

## Estrutura

```text
weather_regression_cp/
├── app.py
├── executar_pipeline.py
├── notebook.ipynb
├── requirements.txt
├── README.md
├── dados/
│   ├── clima_raw.csv          # criado após a coleta
│   └── clima_tratado.csv      # criado após o tratamento
├── modelo/
│   ├── modelo_final.joblib    # criado após o treinamento
│   ├── metricas.csv
│   └── metadata.json
└── src/
    ├── __init__.py
    ├── config.py
    ├── coleta_dados.py
    ├── preparar_dados.py
    └── treinar_modelos.py
```

## Como abrir no PyCharm

1. Extraia a pasta.
2. No PyCharm, selecione **Open** e abra a pasta `weather_regression_cp`.
3. Crie ou selecione um ambiente virtual.
4. Abra o Terminal do PyCharm.

## Instalação

```bash
pip install -r requirements.txt
```

## Jeito mais rápido de executar tudo

```bash
python executar_pipeline.py
```

Esse comando:

1. baixa os dados históricos;
2. salva `dados/clima_raw.csv`;
3. transforma registros horários em uma linha por cidade/dia;
4. salva `dados/clima_tratado.csv`;
5. treina baseline, regressão simples, múltipla e polinomial;
6. calcula MAE, RMSE e R²;
7. escolhe o modelo final com critério de desempenho + parcimônia;
8. salva o modelo em `modelo/modelo_final.joblib`.

Depois execute:

```bash
streamlit run app.py
```

## Notebook

O arquivo `notebook.ipynb` contém a estrutura acadêmica completa:

- proposição do problema;
- hipóteses;
- fonte e dicionário dos dados;
- data wrangling;
- análise exploratória;
- baseline;
- regressão linear simples;
- regressão linear múltipla;
- regressão polinomial;
- MAE, RMSE e R²;
- interpretação de coeficientes;
- análise de resíduos;
- QQ-Plot;
- VIF;
- escolha do modelo;
- limitações e conclusão.

Abra o notebook no PyCharm e use **Run All** depois de instalar as dependências.

## Critério de escolha do modelo

O projeto não escolhe automaticamente pelo maior R².

Entre os modelos não-baseline, identifica o menor RMSE. Modelos cujo RMSE esteja
até 2% acima do melhor são tratados como desempenho semelhante; entre eles,
é escolhido o modelo mais simples. Isso valoriza desempenho e interpretabilidade.

## Observação acadêmica importante

A precipitação fornecida pela Open-Meteo em um horário representa a soma da
**hora precedente**. Portanto, `precipitacao_09h` não representa a chuva
acumulada de toda a manhã.

A aplicação é um projeto acadêmico de regressão e não deve ser apresentada
como substituta de um sistema meteorológico operacional.
