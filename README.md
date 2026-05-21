# 🥊 UFC — Previsão de Vencedor com Boosting & Ensemble

**Tema 5 — Modelos de Boosting e Ensemble: Alta Performance**  
Disciplina: Análise de Dados com Machine Learning  

---

## 📌 Problema

Dado o desempenho dos dois lutadores dentro do octógono, **quem venceu a luta?**

No UFC, cada combate tem dois cantos:
- 🔴 **Red Corner** — favorito, campeão ou mais bem ranqueado
- 🔵 **Blue Corner** — desafiante ou azarão

O Red vence **67.4%** das lutas — mas intuição e favoritismo têm viés. O objetivo é construir um modelo que aprenda **o que realmente decide uma luta** a partir dos dados.

---

## 📂 Dataset

| Item | Detalhe |
|---|---|
| Fonte | [UFC Fight Data — Kaggle](https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset) |
| Total de lutas | 6.012 |
| Lutas usadas no modelo | 2.486 (após parse e remoção de nulos) |
| Target | `red_win` — 1 se Red venceu, 0 se Blue venceu |
| Features | 16 diferenciais Red − Blue |

---

## 🔧 Pipeline

### 1. Coleta e Limpeza
- Remoção de 110 linhas sem vencedor (empates/NC)
- Parse de colunas no formato `"41 of 103"` → número
- Parse de percentuais `"39%"` → decimal
- Parse de tempo de controle `"1:15"` → segundos

### 2. EDA (Análise Exploratória)
- Distribuição do target: Red 67.4% x Blue 32.6%
- Diferencial de golpes significativos entre os lutadores
- Top 10 correlações com a vitória

### 3. Pré-processamento
- Engenharia de features: 15 diferenciais `Red − Blue` por estatística
- Divisão treino/teste: 80% / 20% estratificada
- Normalização com `StandardScaler`

### 4. Treinamento — 3 modelos em progressão

| Modelo | Acurácia | F1-Score | ROC-AUC |
|---|---|---|---|
| Árvore de Decisão | 80.5% | 0.853 | 0.835 |
| AdaBoost | 84.9% | 0.885 | 0.914 |
| **XGBoost** | **85.1%** | **0.887** | **0.916** |

### 5. Avaliação
- Métricas: Acurácia, F1-Score, Precisão, Recall, ROC-AUC
- Curva ROC para todos os modelos
- Feature Importance do XGBoost

### 6. Visualização AVD
- App Streamlit interativo com gráficos Plotly
- Comparação de modelos simples vs. ensemble (barras empilhadas)

---

## ⚠️ Overfitting

O Boosting é suscetível a overfitting pois cada rodada foca nos erros anteriores. O XGBoost evita com:

- `max_depth=4` — limita profundidade das árvores
- `learning_rate=0.1` — aprendizado lento e controlado
- `subsample=0.8` — usa 80% dos dados por rodada
- `colsample_bytree=0.8` — usa 80% das features por árvore

---

## 📊 Resultados

O **XGBoost** foi o melhor modelo:
- **85.1% de acurácia** em 498 lutas de teste
- **89.2% de recall** — acertou 290 de 325 vitórias do Red
- **Feature mais decisiva:** golpes significativos (`SIG STR`)

> *Quem acerta mais golpes significativos vence em 9 de cada 10 lutas.*

---

## 🚀 Como rodar

### Pipeline completo (gera os 6 PNGs)
```bash
python analise_ufc.py
```

### App Streamlit interativo
```bash
streamlit run app.py
```

Acesse em: `http://localhost:8501`

---

## 📁 Estrutura do Projeto

```
tema5_boosting/
├── analise_ufc.py        # Pipeline completo (gera os PNGs)
├── app.py                # App Streamlit interativo
├── README.md             # Este arquivo
└── graficos/
    ├── grafico1_distribuicao.png         # EDA: Red vs Blue
    ├── grafico2_golpes.png               # EDA: Diferencial de golpes
    ├── grafico3_correlacoes.png          # EDA: Top 10 correlações
    ├── grafico4_metricas.png             # Avaliação: Comparação de modelos
    ├── grafico5_roc.png                  # Avaliação: Curva ROC
    └── grafico6_feature_importance.png   # Avaliação: Feature Importance
```

---

## 📚 Referências

- Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, Cap. 10
- XGBoost Documentation Tutorials
- Scikit-Learn User Guide
- Kaggle — UFC datasets
