# Tech Challenge - Fase 3: Machine Learning Engineering ✈️
## Análise e Previsão de Atrasos de Voos nos EUA

Este projeto foi desenvolvido como parte do **Tech Challenge (Fase 3)** da Pos Tech em Machine Learning Engineering FIAP. O objetivo principal é criar um pipeline de ciência de dados para prever e analisar atrasos em voos comerciais, utilizando abordagens de aprendizagem supervisionada e não supervisionada.

---

## Sobre o Projeto

O transporte aéreo é fundamental para a economia global, mas os atrasos geram custos elevados e insatisfação. Este projeto utiliza dados históricos de voos nos EUA para responder a perguntas críticas:
- Qual a probabilidade de um voo atrasar? (Classificação)
- Se atrasar, qual será a duração do atraso? (Regressão)
- Existem padrões ou grupos de aeroportos/rotas com comportamentos semelhantes? (Não Supervisionado)

---

## Tecnologias Utilizadas

- **Linguagem:** Python 3.11+
- **Bibliotecas Principais:** Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Optuna, Matplotlib, Seaborn.
- **Ambiente:** Jupyter Notebooks.

---

## Estrutura do Projeto

    - Limpeza de dados e tratamento de valores nulos (ex: regras para voos cancelados).
    - Análise Exploratória de Dados (EDA) com visualizações de correlação e sazonalidade.
    - Implementação do modelo de **Classificação** para prever a ocorrência de atraso.
    - Focado no modelo de **Regressão**.
    - Utilização do **Optuna** para otimização de hiperparâmetros.
    - Comparação entre modelos (XGBoost, Regressão Linear, Random Forest).

---

## Modelos e Resultados


### 1. Classificação
O objetivo foi prever se um voo teria um atraso. 
- **Melhor Modelo:** LightGBM.
- **Métricas:** Acurácia de ~87% e F1-Score de ~0.61.

### 2. Regressão
Previsão do tempo exato de atraso (em minutos).
- **Melhor Modelo:** **XGBoost**.
- **Performance:** - **R²:** 0.92 (o modelo explica 92% da variância dos dados).
    - **MAE (Erro Médio Absoluto):** 6.44 minutos.

### 3. Aprendizagem Não Supervisionada
Aplicação de técnicas de **Clusterização** (K-Means) e **Redução de Dimensionalidade** (PCA) para identificar perfis de aeroportos e rotas críticas, permitindo uma visão estratégica sobre a infraestrutura aérea.

### 3. Aprendizagem Não Supervisionada: Clusterização
Identificar perfis semelhantes entre aeroportos e rotas para descobrir gargalos na malha aérea.
Aplicação de **K-Means** (Clusterização) e **PCA** (Redução de Dimensionalidade)
Permitiu agrupar aeroportos "críticos" onde o tempo de *Taxiing Out* e atrasos de partida são recorrentes, facilitando decisões estratégicas.

---

## 🛠️ Tecnologias e Bibliotecas

- **Linguagem:** Python
- **Modelagem:** Scikit-learn, XGBoost, LightGBM, Optuna.
- **Processamento:** Pandas, NumPy, Category Encoders.
- **Visualização:** Matplotlib, Seaborn, Plotly.


---

## 🚀 Como Executar

1. **Clonar o repositório:**
   ```bash
    git clone [https://github.com/Igor-wcs/Projeto_FIAP_Tech_Challenge_Fase_3.git](https://github.com/Igor-wcs/Projeto_FIAP_Tech_Challenge_Fase_3.git)
    ```
