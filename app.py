
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

# ==========================================
# 1. CONFIGURAÇÕES DA PÁGINA
# ==========================================

st.set_page_config(page_title="Sistema de Apoio à Decisão")

st.title("Sistema de Apoio à Decisão")

st.write("Análise de autenticidade de cédulas")


# ==========================================
# 2. CARREGAR A BASE DE DADOS
# ==========================================

colunas = ["variance", "skewness", "curtosis", "entropy", "class"]

dados = pd.read_csv(
    "data_banknote_authentication.txt",
    header=None,
    names=colunas
)

st.subheader("Base de dados utilizada")

st.write("Quantidade de registros:", dados.shape[0])

st.write("Quantidade de registros por classificação:")

st.write(dados["class"].value_counts())

st.write("Visualização dos primeiros registros:")

st.dataframe(dados.head())


# ==========================================
# 3. SEPARAR AS CARACTERÍSTICAS E A CLASSIFICAÇÃO
# ==========================================

X = dados[["variance", "skewness", "curtosis", "entropy"]]

y = dados["class"]


# ==========================================
# 4. DIVIDIR OS DADOS EM TREINAMENTO E TESTE
# ==========================================

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. TREINAR A ÁRVORE DE DECISÃO
# ==========================================

modelo_arvore = DecisionTreeClassifier(random_state=42)

modelo_arvore.fit(X_treino, y_treino)


# ==========================================
# 6. TREINAR A REGRESSÃO LOGÍSTICA
# ==========================================

padronizador = StandardScaler()

X_treino_padronizado = padronizador.fit_transform(X_treino)

X_teste_padronizado = padronizador.transform(X_teste)

modelo_logistico = LogisticRegression(random_state=42)

modelo_logistico.fit(X_treino_padronizado, y_treino)


# ==========================================
# 7. REALIZAR AS PREVISÕES
# ==========================================

previsoes_arvore = modelo_arvore.predict(X_teste)

previsoes_logistica = modelo_logistico.predict(X_teste_padronizado)


# ==========================================
# 8. CALCULAR AS MATRIZES DE CONFUSÃO
# ==========================================

matriz_arvore = confusion_matrix(
    y_teste, previsoes_arvore, labels=[0, 1]
)

matriz_logistica = confusion_matrix(
    y_teste, previsoes_logistica, labels=[0, 1]
)


# ==========================================
# 9. CALCULAR OS INDICADORES DOS MODELOS
# ==========================================

precisao_arvore = precision_score(y_teste, previsoes_arvore)

revocacao_arvore = recall_score(y_teste, previsoes_arvore)

fscore_arvore = f1_score(y_teste, previsoes_arvore)


precisao_logistica = precision_score(y_teste, previsoes_logistica)

revocacao_logistica = recall_score(y_teste, previsoes_logistica)

fscore_logistica = f1_score(y_teste, previsoes_logistica)


# ==========================================
# 10. SELECIONAR 12 EXEMPLOS PARA OS TESTES MANUAIS
# ==========================================

amostras_teste = X_teste.copy()

amostras_teste["class"] = y_teste

exemplos_classe_0 = amostras_teste[
    amostras_teste["class"] == 0
].head(6)

exemplos_classe_1 = amostras_teste[
    amostras_teste["class"] == 1
].head(6)

exemplos = pd.concat([
    exemplos_classe_0,
    exemplos_classe_1
])


# ==========================================
# 11. APRESENTAR A AVALIAÇÃO DOS MODELOS
# ==========================================

st.subheader("Avaliação dos modelos")

st.write("Matriz de confusão - Árvore de Decisão")

st.dataframe(pd.DataFrame(
    matriz_arvore,
    index=["Real: 0", "Real: 1"],
    columns=["Previsto: 0", "Previsto: 1"]
))


st.write("Matriz de confusão - Regressão Logística")

st.dataframe(pd.DataFrame(
    matriz_logistica,
    index=["Real: 0", "Real: 1"],
    columns=["Previsto: 0", "Previsto: 1"]
))


# Tabela comparativa dos indicadores

resultados = pd.DataFrame({
    "Indicador": ["Precisão", "Revocação", "F-Score"],
    "Árvore de Decisão": [
        precisao_arvore,
        revocacao_arvore,
        fscore_arvore
    ],
    "Regressão Logística": [
        precisao_logistica,
        revocacao_logistica,
        fscore_logistica
    ]
})

st.write("Comparação dos indicadores")

st.dataframe(
    resultados.style.format({
        "Árvore de Decisão": "{:.2%}",
        "Regressão Logística": "{:.2%}"
    })
)


# ==========================================
# 12. APRESENTAR OS 12 EXEMPLOS SELECIONADOS
# ==========================================

st.subheader("12 exemplos selecionados para os testes")

st.write(
    "Utilize os valores abaixo para realizar as classificações manuais."
)

st.dataframe(exemplos)


# ==========================================
# 13. INTERFACE PARA CLASSIFICAÇÃO MANUAL
# ==========================================

st.subheader("Analisar uma cédula")

st.write("Digite os valores das características da cédula:")

variancia = st.number_input("Variância (Variance)", value=0.0)

assimetria = st.number_input("Assimetria (Skewness)", value=0.0)

curtose = st.number_input("Curtose (Curtosis)", value=0.0)

entropia = st.number_input("Entropia (Entropy)", value=0.0)


# Escolher o método de classificação

metodo = st.selectbox(
    "Escolha o método:",
    ["Árvore de Decisão", "Regressão Logística"]
)


# Botão para realizar a classificação

if st.button("Classificar cédula"):

    novo_exemplo = pd.DataFrame(
        [[variancia, assimetria, curtose, entropia]],
        columns=["variance", "skewness", "curtosis", "entropy"]
    )

    if metodo == "Árvore de Decisão":

        resultado = modelo_arvore.predict(novo_exemplo)

    else:

        exemplo_padronizado = padronizador.transform(novo_exemplo)

        resultado = modelo_logistico.predict(exemplo_padronizado)

    st.subheader("Resultado da classificação")

    if resultado[0] == 0:

        st.success("Cédula classificada como VERDADEIRA.")

    else:

        st.error("Cédula classificada como FALSA.")
