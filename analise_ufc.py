
# TEMA 5: Modelos de Boosting e Ensemble — Alta Performance
# Dataset: UFC Fight Data (6.012 lutas)
# Problema: Prever se o lutador do lado Vermelho (Red) vence a luta


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, f1_score, precision_score, recall_score
)
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor':  '#0E1117',
    'axes.facecolor':    '#1A1D27',
    'axes.edgecolor':    '#2E3250',
    'axes.grid':         True,
    'grid.color':        '#2E3250',
    'grid.linewidth':    0.8,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.spines.left':  False,
    'axes.spines.bottom':False,
    'font.family':       'sans-serif',
    'axes.titlesize':    14,
    'axes.titleweight':  'bold',
    'axes.titlepad':     14,
    'axes.labelsize':    11,
    'axes.labelcolor':   '#AAAAAA',
    'xtick.color':       '#AAAAAA',
    'ytick.color':       '#AAAAAA',
    'text.color':        '#FAFAFA',
    'figure.dpi':        150,
})

# 1. DEFINIÇÃO DO PROBLEMA

print("=" * 60)
print("TEMA 5: Boosting e Ensemble — Previsão de Lutas UFC")
print("Problema: Dado o desempenho dentro do octógono,")
print("          quem venceu a luta?")
print("=" * 60)


# 2. CARREGAMENTO E LIMPEZA DOS DADOS

print("\n[1/6] Carregando dados...")

DATA_PATH = r"C:\Users\beloa\Documents\Codex\2026-05-02\consegue-vizualizao-meu-crusor\analise_zips\nota10\projeto-grafos-main\parte_2\data\raw_total_fight_data.csv"

df_raw = pd.read_csv(DATA_PATH, sep=';')
print(f"  Shape original: {df_raw.shape}")

# --- Criar target binário: 1 se Red venceu, 0 se Blue venceu ---
df_raw = df_raw.dropna(subset=['Winner'])
df_raw['red_win'] = (df_raw['Winner'] == df_raw['R_fighter']).astype(int)

# Remover lutas sem vencedor claro (empates / NC)
df_raw = df_raw[df_raw['Winner'].isin(df_raw['R_fighter'].tolist() + df_raw['B_fighter'].tolist())]
print(f"  Shape após remover nulos: {df_raw.shape}")
print(f"  Vitórias Red: {df_raw['red_win'].mean():.1%} | Vitórias Blue: {(1 - df_raw['red_win']).mean():.1%}")

# --- Parser de colunas "X of Y" → extrai tentados e acertos ---
def parse_of_col(series):
    """Transforma '41 of 103' em (41, 103). Retorna apenas os acertos."""
    def _parse(val):
        try:
            parts = str(val).split(' of ')
            return float(parts[0])
        except Exception:
            return np.nan
    return series.apply(_parse)

def parse_pct_col(series):
    """Transforma '39%' em 0.39."""
    def _parse(val):
        try:
            return float(str(val).replace('%', '').replace('---', 'nan')) / 100
        except Exception:
            return np.nan
    return series.apply(_parse)

def parse_ctrl_col(series):
    """Transforma '1:15' em segundos totais."""
    def _parse(val):
        try:
            parts = str(val).split(':')
            return int(parts[0]) * 60 + int(parts[1])
        except Exception:
            return np.nan
    return series.apply(_parse)

# Colunas "X of Y"
of_cols = ['R_SIG_STR.', 'B_SIG_STR.', 'R_TOTAL_STR.', 'B_TOTAL_STR.',
           'R_TD', 'B_TD', 'R_HEAD', 'B_HEAD', 'R_BODY', 'B_BODY',
           'R_LEG', 'B_LEG', 'R_DISTANCE', 'B_DISTANCE',
           'R_CLINCH', 'B_CLINCH', 'R_GROUND', 'B_GROUND']

# Colunas de percentual
pct_cols = ['R_SIG_STR_pct', 'B_SIG_STR_pct', 'R_TD_pct', 'B_TD_pct']

# Colunas de tempo
ctrl_cols = ['R_CTRL', 'B_CTRL']

df = df_raw.copy()
for col in of_cols:
    df[col] = parse_of_col(df[col])
for col in pct_cols:
    df[col] = parse_pct_col(df[col])
for col in ctrl_cols:
    df[col] = parse_ctrl_col(df[col])

# --- Engenharia de features: diferencial Red - Blue ---
numeric_pairs = {
    'KD':          ('R_KD',          'B_KD'),
    'SIG_STR':     ('R_SIG_STR.',    'B_SIG_STR.'),
    'SIG_STR_pct': ('R_SIG_STR_pct', 'B_SIG_STR_pct'),
    'TOTAL_STR':   ('R_TOTAL_STR.',  'B_TOTAL_STR.'),
    'TD':          ('R_TD',          'B_TD'),
    'TD_pct':      ('R_TD_pct',      'B_TD_pct'),
    'SUB_ATT':     ('R_SUB_ATT',     'B_SUB_ATT'),
    'REV':         ('R_REV',         'B_REV'),
    'CTRL':        ('R_CTRL',        'B_CTRL'),
    'HEAD':        ('R_HEAD',        'B_HEAD'),
    'BODY':        ('R_BODY',        'B_BODY'),
    'LEG':         ('R_LEG',         'B_LEG'),
    'DISTANCE':    ('R_DISTANCE',    'B_DISTANCE'),
    'CLINCH':      ('R_CLINCH',      'B_CLINCH'),
    'GROUND':      ('R_GROUND',      'B_GROUND'),
}

for feat, (r_col, b_col) in numeric_pairs.items():
    df[f'DIFF_{feat}'] = df[r_col] - df[b_col]

# Features finais: diferenciais + last_round
diff_features = [f'DIFF_{f}' for f in numeric_pairs] + ['last_round']
df_model = df[diff_features + ['red_win']].dropna()
print(f"  Shape para modelagem: {df_model.shape}")


# 3. EDA — ANÁLISE EXPLORATÓRIA

print("\n[2/6] Análise Exploratória de Dados (EDA)...")

# --- Gráfico 1: Distribuição do target ---
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#0E1117')
counts = df_raw['red_win'].value_counts().sort_index()
bars = ax.bar(['Blue Venceu', 'Red Venceu'], counts.values,
              color=['#42A5F5', '#EF5350'], edgecolor='none', width=0.45)
ax.set_title('Distribuição da Variável Alvo — UFC')
ax.set_ylabel('Número de Lutas')
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            f'{count:,}\n({count / len(df_raw) * 100:.1f}%)',
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_ylim(0, max(counts.values) * 1.3)
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico1_distribuicao.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico1_distribuicao.png")

# --- Gráfico 2: Diferencial de Golpes Significativos ---
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('#0E1117')
sig_clip = df_model['DIFF_SIG_STR'].dropna().clip(-100, 150)
ax.hist(sig_clip, bins=40, color='#26C6DA', edgecolor='none', alpha=0.85)
ax.axvline(0, color='#EF5350', linestyle='--', linewidth=2, label='Empate')
ax.set_title('Diferencial de Golpes Significativos (Red − Blue)')
ax.set_xlabel('Diferença de Golpes')
ax.set_ylabel('Frequência')
ax.legend(framealpha=0.2)
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico2_golpes.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico2_golpes.png")

# --- Gráfico 3: Correlações ---
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('#0E1117')
corr = df_model.corr()['red_win'].drop('red_win').abs().sort_values(ascending=False).head(10)
corr_sorted = corr.sort_values()
labels = [l.replace('DIFF_', '').replace('_', ' ') for l in corr_sorted.index]
colors_corr = ['#FFA726' if v >= corr_sorted.max()*0.7 else '#78909C' for v in corr_sorted.values]
bars = ax.barh(labels, corr_sorted.values, color=colors_corr, edgecolor='none', height=0.6)
ax.set_title('Top 10 Correlações com Vitória do Red')
ax.set_xlabel('Correlação Absoluta')
for bar, v in zip(bars, corr_sorted.values):
    ax.text(v + 0.005, bar.get_y() + bar.get_height()/2,
            f'{v:.3f}', va='center', fontsize=9, color='#CCCCCC')
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico3_correlacoes.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico3_correlacoes.png")


# 4. PRÉ-PROCESSAMENTO

print("\n[3/6] Pré-processamento...")

X = df_model[diff_features]
y = df_model['red_win']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"  Treino : {X_train.shape[0]} lutas")
print(f"  Teste  : {X_test.shape[0]} lutas")
print(f"  Features: {X_train.shape[1]}")


# 5. TREINAMENTO DOS MODELOS

print("\n[4/6] Treinando modelos...")

modelos = {
    'Árvore de Decisão': DecisionTreeClassifier(max_depth=5, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )
}

resultados = {}
for nome, modelo in modelos.items():
    modelo.fit(X_train_sc, y_train)
    y_pred = modelo.predict(X_test_sc)
    y_prob = modelo.predict_proba(X_test_sc)[:, 1]

    resultados[nome] = {
        'modelo':    modelo,
        'y_pred':    y_pred,
        'y_prob':    y_prob,
        'accuracy':  accuracy_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'roc_auc':   roc_auc_score(y_test, y_prob),
    }
    r = resultados[nome]
    print(f"  {nome:25s} | Acurácia: {r['accuracy']:.3f} | F1: {r['f1']:.3f} | ROC-AUC: {r['roc_auc']:.3f}")


# 6. AVALIAÇÃO + VISUALIZAÇÃO AVD

print("\n[5/6] Gerando visualizações AVD...")

cores_modelos = {
    'Árvore de Decisão': '#5C8AFF',
    'AdaBoost':          '#FFA726',
    'XGBoost':           '#66BB6A',
}

# --- Gráfico 2: Comparação de métricas ---
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor('#0E1117')
metricas_keys   = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
metricas_labels = ['Acurácia', 'F1-Score', 'Precisão', 'Recall', 'ROC-AUC']
x = np.arange(len(metricas_labels))
bottom = np.zeros(len(metricas_labels))
for nome, res in resultados.items():
    vals = np.array([res[m] for m in metricas_keys])
    bars = ax.bar(x, vals, bottom=bottom, label=nome,
                  color=cores_modelos[nome], edgecolor='none', alpha=0.9)
    for rect, v in zip(bars, vals):
        if v > 0.08:
            ax.text(rect.get_x() + rect.get_width()/2,
                    rect.get_y() + rect.get_height()/2,
                    f'{v:.2f}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    bottom += vals
ax.set_title('Comparação de Performance — Simples vs. Ensemble (Empilhado)')
ax.set_xticks(x)
ax.set_xticklabels(metricas_labels)
ax.set_ylim(0, 3.4)
ax.set_ylabel('Score Acumulado')
ax.legend(loc='upper right', framealpha=0.2)
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico4_metricas.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico4_metricas.png")

# --- Gráfico 3: Curva ROC ---
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#0E1117')
for nome, res in resultados.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, label=f"{nome}  (AUC = {res['roc_auc']:.3f})",
            color=cores_modelos[nome], linewidth=2.5)
ax.plot([0, 1], [0, 1], color='#555555', linestyle='--', linewidth=1, label='Aleatório')
ax.fill_between([0, 1], [0, 1], alpha=0.06, color='#555555')
ax.set_title('Curva ROC — Comparação dos Modelos')
ax.set_xlabel('Taxa de Falso Positivo (FPR)')
ax.set_ylabel('Taxa de Verdadeiro Positivo (TPR)')
ax.legend(loc='lower right', framealpha=0.2)
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico5_roc.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico5_roc.png")

# --- Gráfico 4: Feature Importance ---
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('#0E1117')
xgb_model = resultados['XGBoost']['modelo']
feat_names = [f.replace('DIFF_', '').replace('_', ' ') for f in diff_features]
importances = pd.Series(xgb_model.feature_importances_, index=feat_names)
top10 = importances.nlargest(10).sort_values()
colors_fi = ['#EF5350' if v >= top10.max() * 0.7 else '#5C8AFF' for v in top10.values]
bars = ax.barh(top10.index, top10.values, color=colors_fi, edgecolor='none', height=0.6)
ax.set_title('Feature Importance — XGBoost (Top 10 variáveis mais decisivas)')
ax.set_xlabel('Importância Relativa')
for bar, v in zip(bars, top10.values):
    ax.text(v + 0.001, bar.get_y() + bar.get_height()/2,
            f'{v:.3f}', va='center', fontsize=9, color='#CCCCCC')
plt.tight_layout(pad=2)
plt.savefig('graficos/grafico6_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#0E1117')
plt.close()
print("  -> Salvo: grafico6_feature_importance.png")


# 7. INTERPRETAÇÃO DE NEGÓCIO

print("\n[6/6] Interpretação de Negócio")
print("=" * 60)

melhor_nome = max(resultados, key=lambda x: resultados[x]['roc_auc'])
r = resultados[melhor_nome]

print(f"  Melhor modelo : {melhor_nome}")
print(f"  ROC-AUC       : {r['roc_auc']:.4f}")
print(f"  F1-Score      : {r['f1']:.4f}")
print(f"  Acurácia      : {r['accuracy']:.4f}")

cm_final = confusion_matrix(y_test, r['y_pred'])
verdadeiros_pos = cm_final[1, 1]
falsos_neg      = cm_final[1, 0]
total_red_wins  = verdadeiros_pos + falsos_neg

print(f"\n  Em {len(y_test)} lutas analisadas:")
print(f"  -> {total_red_wins} terminaram com vitória do Red")
print(f"  -> O XGBoost acertou {verdadeiros_pos} ({verdadeiros_pos/total_red_wins:.1%} de recall)")
print(f"\n  Feature mais decisiva: {importances.idxmax()}")
print(f"  -> Quem acerta mais golpes significativos domina a previsão")

print("=" * 60)
print("\nCódigo concluído! Arquivos gerados: eda_ufc.png, avaliacao_ufc.png")
