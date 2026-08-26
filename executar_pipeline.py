from src.coleta_dados import coletar_dados
from src.preparar_dados import preparar_dados
from src.treinar_modelos import treinar_e_avaliar, salvar_modelo_final


def main():
    print("=" * 70)
    print("1/3 - COLETA DOS DADOS HISTÓRICOS")
    print("=" * 70)
    df_raw = coletar_dados(salvar=True)
    print("\n" + "=" * 70)
    print("2/3 - PREPARAÇÃO DA BASE")
    print("=" * 70)
    df = preparar_dados(df_raw=df_raw, salvar=True)
    print("\n" + "=" * 70)
    print("3/3 - TREINAMENTO, AVALIAÇÃO E ARTEFATOS")
    print("=" * 70)
    avaliacao = treinar_e_avaliar(df)
    print("\nComparação dos modelos:")
    print(avaliacao["metricas"].to_string(index=False))
    nome = salvar_modelo_final(df, avaliacao)
    print("\nPipeline concluído com sucesso.")
    print(f"Modelo escolhido: {nome}")
    print("Agora execute: streamlit run app.py")


if __name__ == "__main__":
    main()
