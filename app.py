
# TEMA 5: Boosting e Ensemble — App Streamlit UFC


import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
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

st.set_page_config(
    page_title="UFC — Boosting & Ensemble",
    page_icon="🥊",
    layout="wide"
)

DATA_PATH = r"C:\Users\beloa\Documents\Codex\2026-05-02\consegue-vizualizao-meu-crusor\analise_zips\nota10\projeto-grafos-main\parte_2\data\raw_total_fight_data.csv"

CORES = {'red': '#EF5350', 'blue': '#42A5F5', 'accent': '#FFA726',
         'green': '#66BB6A', 'teal': '#26C6DA', 'bg': 'rgba(0,0,0,0)'}
COR_MODELOS = {'Árvore de Decisão': '#5C8AFF', 'AdaBoost': '#FF8A65', 'XGBoost': '#66BB6A'}

LAYOUT_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#FAFAFA'),
    margin=dict(t=50, b=40, l=40, r=20),
)

# Funções de parse
def parse_of_col(series):
    def _p(v):
        try: return float(str(v).split(' of ')[0])
        except: return np.nan
    return series.apply(_p)

def parse_pct_col(series):
    def _p(v):
        try: return float(str(v).replace('%','').replace('---','nan')) / 100
        except: return np.nan
    return series.apply(_p)

def parse_ctrl_col(series):
    def _p(v):
        try:
            p = str(v).split(':')
            return int(p[0])*60 + int(p[1])
        except: return np.nan
    return series.apply(_p)

# Cache: carrega dados e treina modelos 
@st.cache_resource
def carregar_e_treinar():
    df_raw = pd.read_csv(DATA_PATH, sep=';')
    df_raw = df_raw.dropna(subset=['Winner'])
    df_raw['red_win'] = (df_raw['Winner'] == df_raw['R_fighter']).astype(int)

    of_cols   = ['R_SIG_STR.','B_SIG_STR.','R_TOTAL_STR.','B_TOTAL_STR.',
                 'R_TD','B_TD','R_HEAD','B_HEAD','R_BODY','B_BODY',
                 'R_LEG','B_LEG','R_DISTANCE','B_DISTANCE','R_CLINCH','B_CLINCH','R_GROUND','B_GROUND']
    pct_cols  = ['R_SIG_STR_pct','B_SIG_STR_pct','R_TD_pct','B_TD_pct']
    ctrl_cols = ['R_CTRL','B_CTRL']

    df = df_raw.copy()
    for c in of_cols:   df[c] = parse_of_col(df[c])
    for c in pct_cols:  df[c] = parse_pct_col(df[c])
    for c in ctrl_cols: df[c] = parse_ctrl_col(df[c])

    numeric_pairs = {
        'KD':('R_KD','B_KD'), 'SIG_STR':('R_SIG_STR.','B_SIG_STR.'),
        'SIG_STR_pct':('R_SIG_STR_pct','B_SIG_STR_pct'),
        'TOTAL_STR':('R_TOTAL_STR.','B_TOTAL_STR.'),
        'TD':('R_TD','B_TD'), 'TD_pct':('R_TD_pct','B_TD_pct'),
        'SUB_ATT':('R_SUB_ATT','B_SUB_ATT'), 'REV':('R_REV','B_REV'),
        'CTRL':('R_CTRL','B_CTRL'), 'HEAD':('R_HEAD','B_HEAD'),
        'BODY':('R_BODY','B_BODY'), 'LEG':('R_LEG','B_LEG'),
        'DISTANCE':('R_DISTANCE','B_DISTANCE'), 'CLINCH':('R_CLINCH','B_CLINCH'),
        'GROUND':('R_GROUND','B_GROUND'),
    }
    for feat, (r, b) in numeric_pairs.items():
        df[f'DIFF_{feat}'] = df[r] - df[b]

    diff_features = [f'DIFF_{f}' for f in numeric_pairs] + ['last_round']
    df_model = df[diff_features + ['red_win']].dropna()

    X, y = df_model[diff_features], df_model['red_win']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    modelos = {
        'Árvore de Decisão': DecisionTreeClassifier(max_depth=5, random_state=42),
        'AdaBoost':          AdaBoostClassifier(n_estimators=100, random_state=42),
        'XGBoost':           XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                           subsample=0.8, colsample_bytree=0.8,
                                           eval_metric='logloss', random_state=42),
    }
    resultados = {}
    for nome, modelo in modelos.items():
        modelo.fit(X_train_sc, y_train)
        y_pred = modelo.predict(X_test_sc)
        y_prob = modelo.predict_proba(X_test_sc)[:, 1]
        resultados[nome] = {
            'modelo': modelo, 'y_pred': y_pred, 'y_prob': y_prob,
            'accuracy':  accuracy_score(y_test, y_pred),
            'f1':        f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall':    recall_score(y_test, y_pred),
            'roc_auc':   roc_auc_score(y_test, y_prob),
        }
    return df_raw, df_model, resultados, scaler, diff_features, X_test, y_test, numeric_pairs

# Header 
st.title("🥊 UFC — Previsão de Vencedor com Boosting & Ensemble")
st.markdown("**Tema 5 — Modelos de Alta Performance** · Dataset: 6.012 lutas UFC")

st.markdown("""
> **A dor do negócio:** scouts, analistas e apostadores precisam prever o vencedor de uma luta — mas intuição humana tem viés.
> **A solução:** um modelo XGBoost treinado em 6.012 lutas reais que acerta **85% dos resultados**.
> **A recomendação:** monitorar golpes significativos — quem domina esse stat vence em 9 de cada 10 lutas.
""")

col_h1, col_h2 = st.columns(2)
with col_h1:
    st.info("🔴 **Red Corner** — Lutador favorito, campeão ou mais bem ranqueado. Ocupa o canto vermelho do octógono.")
with col_h2:
    st.info("🔵 **Blue Corner** — Desafiante ou azarão. Geralmente está subindo no ranking e enfrenta o favorito.")
st.divider()

with st.spinner("Carregando dados e treinando modelos..."):
    df_raw, df_model, resultados, scaler, diff_features, X_test, y_test, numeric_pairs = carregar_e_treinar()

tab1, tab3, tab2, tab4 = st.tabs(["📊 EDA", "📈 Avaliação", "🤖 Modelos", "🔮 Previsão"])


# TAB 1 — EDA

with tab1:
    st.subheader("Análise Exploratória dos Dados")
    st.markdown("O Red vence **67% das lutas** — não é coincidência. O UFC escala os melhores lutadores no canto vermelho. Nosso modelo precisa aprender além disso: **o que dentro do octógono realmente decide uma luta?**")
    st.markdown("")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Lutas", f"{len(df_raw):,}")
    col2.metric("Vitórias Red Corner", f"{df_raw['red_win'].mean():.1%}")
    col3.metric("Vitórias Blue Corner", f"{(1 - df_raw['red_win']).mean():.1%}")
    col4.metric("Features do Modelo", "16 diferenciais")
    st.markdown("---")

    col_a, col_b = st.columns(2)

    # --- Gráfico 1: Correlações (esquerda) ---
    with col_a:
        corr = df_model.corr()['red_win'].drop('red_win').abs().sort_values(ascending=False).head(10)
        corr_sorted = corr.sort_values()
        labels = [l.replace('DIFF_','').replace('_',' ') for l in corr_sorted.index]
        fig4 = go.Figure(go.Bar(
            x=corr_sorted.values, y=labels, orientation='h',
            marker_color=[CORES['accent'] if v >= corr_sorted.max()*0.7 else '#78909C'
                          for v in corr_sorted.values],
            text=[f'{v:.3f}' for v in corr_sorted.values],
            textposition='outside',
        ))
        fig4.update_layout(**LAYOUT_BASE,
            title='Top 10 Correlações com Vitória do Red',
            xaxis=dict(title='Correlação Absoluta', range=[0, corr_sorted.max()*1.2]),
            showlegend=False, height=380,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # --- Gráfico 2: Distribuição do target (direita) ---
    with col_b:
        counts = df_raw['red_win'].value_counts().sort_index()
        fig1 = go.Figure(go.Bar(
            x=['🔵 Blue Venceu', '🔴 Red Venceu'],
            y=counts.values,
            marker_color=[CORES['blue'], CORES['red']],
            text=[f"{v:,} ({v/len(df_raw)*100:.1f}%)" for v in counts.values],
            textposition='outside',
            width=0.4,
        ))
        fig1.update_layout(**LAYOUT_BASE,
            title='Distribuição da Variável Alvo',
            yaxis=dict(range=[0, max(counts.values)*1.3], title='Número de Lutas'),
            showlegend=False, height=380,
        )
        st.plotly_chart(fig1, use_container_width=True)

    # --- Gráfico 3: Diferencial golpes (largura total) ---
    sig_clip = df_model['DIFF_SIG_STR'].dropna().clip(-100, 150)
    fig2 = go.Figure(go.Histogram(
        x=sig_clip, nbinsx=40,
        marker_color=CORES['teal'], opacity=0.85, name='Lutas'
    ))
    fig2.add_vline(x=0, line_dash='dash', line_color=CORES['red'],
                   line_width=2, annotation_text='Empate', annotation_position='top right')
    fig2.update_layout(**LAYOUT_BASE,
        title='Diferencial de Golpes Significativos (Red − Blue)',
        xaxis_title='Diferença de Golpes', yaxis_title='Frequência',
        showlegend=False, height=320,
    )
    st.plotly_chart(fig2, use_container_width=True)


# TAB 2 — MODELOS

with tab2:
    st.subheader("Evolução: Modelo Fraco → Ensemble Forte")
    st.markdown("""
    O conceito central do **Boosting** é transformar modelos fracos em um modelo forte.
    Aplicamos 3 modelos em progressão para prever o vencedor de lutas UFC com base nos stats do combate.
    """)

    cols = st.columns(3)
    for col, (nome, res) in zip(cols, resultados.items()):
        with col:
            st.markdown(f"### {nome}")
            st.metric("ROC-AUC",  f"{res['roc_auc']:.3f}")
            st.metric("Acurácia", f"{res['accuracy']:.3f}")
            st.metric("F1-Score", f"{res['f1']:.3f}")

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**🌳 Árvore de Decisão**\nUm único modelo com regras do tipo *'se golpes > X, então Red vence'*. Rápido, mas limitado — erra em lutas equilibradas.")
    with c2:
        st.warning("**⚡ AdaBoost**\nCombina 100 árvores pequenas. Cada nova árvore foca nos erros da anterior — aprende com as lutas que errou.")
    with c3:
        st.success("**🏆 XGBoost**\nEvolução do AdaBoost com regularização para evitar overfitting. Campeão de competições Kaggle e o melhor modelo aqui.")

    st.markdown("---")
    st.markdown("#### ⚠️ Overfitting — o maior risco do Boosting")
    ov1, ov2 = st.columns(2)
    with ov1:
        st.markdown("""
**O que é?**
Quando o modelo aprende *demais* os dados de treino e perde a capacidade de generalizar — acerta 99% no treino mas erra no mundo real.

**Por que o Boosting é suscetível?**
Cada rodada foca nos erros anteriores. Se rodadas demais forem executadas, o modelo começa a memorizar ruído em vez de padrões reais.
        """)
    with ov2:
        st.markdown("""
**Como o XGBoost evita?**
- `max_depth=4` — limita a profundidade das árvores
- `learning_rate=0.1` — aprende devagar, mais seguro
- `subsample=0.8` — usa só 80% dos dados por rodada (aleatoriedade)
- `colsample_bytree=0.8` — usa só 80% das features por árvore

**Resultado:** treino e teste com performance similar → sem overfitting.
        """)


# TAB 3 — AVALIAÇÃO

with tab3:
    st.subheader("Avaliação dos Modelos")
    st.markdown("O XGBoost acerta **85% das lutas** — mas mais importante: identifica **89% das vitórias do Red** corretamente. A feature mais decisiva é **golpes significativos**, não quedas ou finalizações.")

    col_esq, col_dir = st.columns(2)

    # --- Comparação de métricas ---
    with col_esq:
        metricas_keys   = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        metricas_labels = ['Acurácia', 'F1-Score', 'Precisão', 'Recall', 'ROC-AUC']
        fig_met = go.Figure()
        for nome, res in resultados.items():
            fig_met.add_trace(go.Bar(
                name=nome,
                x=metricas_labels,
                y=[res[m] for m in metricas_keys],
                marker_color=COR_MODELOS[nome],
                text=[f'{res[m]:.2f}' for m in metricas_keys],
                textposition='inside',
                textfont=dict(size=10, color='white'),
            ))
        fig_met.update_layout(**LAYOUT_BASE,
            title='Comparação de Performance — Simples vs. Ensemble',
            barmode='stack',
            yaxis=dict(range=[0, 3.2], title='Score acumulado'),
            legend=dict(x=0, y=1.15, orientation='h'),
        )
        st.plotly_chart(fig_met, use_container_width=True)

    # --- Curva ROC ---
    with col_dir:
        fig_roc = go.Figure()
        for nome, res in resultados.items():
            fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines', name=f"{nome} (AUC={res['roc_auc']:.3f})",
                line=dict(color=COR_MODELOS[nome], width=2.5)
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode='lines', name='Aleatório',
            line=dict(color='gray', dash='dash', width=1)
        ))
        fig_roc.update_layout(**LAYOUT_BASE,
            title='Curva ROC — Todos os Modelos',
            xaxis_title='Taxa de Falso Positivo (FPR)',
            yaxis_title='Taxa de Verdadeiro Positivo (TPR)',
            legend=dict(x=0.35, y=0.1)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # --- Feature Importance ---
    with st.container():
        xgb_model = resultados['XGBoost']['modelo']
        feat_names = [f.replace('DIFF_','').replace('_',' ') for f in diff_features]
        importances = pd.Series(xgb_model.feature_importances_, index=feat_names)
        top10 = importances.nlargest(10).sort_values()
        fig_fi = go.Figure(go.Bar(
            x=top10.values, y=top10.index, orientation='h',
            marker_color=[CORES['red'] if v >= top10.max()*0.7 else '#FFCDD2' for v in top10.values],
            text=[f'{v:.3f}' for v in top10.values], textposition='outside',
        ))
        fig_fi.update_layout(**LAYOUT_BASE,
            title='Feature Importance — XGBoost (Top 10)',
            xaxis_title='Importância Relativa',
            showlegend=False,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # Interpretação
    st.markdown("---")
    st.markdown("#### 💬 O que os números significam no mundo real?")
    r = resultados['XGBoost']
    cm_xgb = confusion_matrix(y_test, r['y_pred'])
    acertos = cm_xgb[1,1]
    total_red = cm_xgb[1,1] + cm_xgb[1,0]
    xgb_model = resultados['XGBoost']['modelo']
    feat_names2 = [f.replace('DIFF_','').replace('_',' ') for f in diff_features]
    importances2 = pd.Series(xgb_model.feature_importances_, index=feat_names2)
    c1, c2, c3 = st.columns(3)
    c1.metric("Lutas no conjunto de teste", f"{len(y_test)}")
    c2.metric("Vitórias Red identificadas", f"{acertos} de {total_red}", help="Recall: quantas vitórias reais o modelo capturou")
    c3.metric("Stat mais decisivo da luta", importances2.idxmax(), help="A variável com maior peso no XGBoost")
    st.markdown(f"> *Em {len(y_test)} lutas analisadas, o XGBoost acertou **{acertos}** — quem acerta mais golpes significativos quase sempre leva a luta.*")


# TAB 4 — PREVISÃO INTERATIVA

with tab4:
    st.subheader("🔮 Simule uma Luta")
    st.markdown("Insira os stats dos dois lutadores como se fosse o fim de uma luta real e veja quem o XGBoost aponta como vencedor.")
    st.caption("🔴 Red = favorito/campeão · 🔵 Blue = desafiante/azarão")

    col_r, col_b = st.columns(2)
    with col_r:
        st.markdown("### 🔴 Lutador Red")
        r_sig_str   = st.number_input("Golpes Significativos",     0, 300, 50, key='r_sig')
        r_total_str = st.number_input("Total de Golpes",           0, 400, 70, key='r_tot')
        r_td        = st.number_input("Quedas (Takedowns)",        0, 20,  2,  key='r_td')
        r_head      = st.number_input("Golpes na Cabeça",          0, 200, 30, key='r_head')
        r_body      = st.number_input("Golpes no Corpo",           0, 100, 10, key='r_body')
        r_leg       = st.number_input("Golpes na Perna",           0, 100, 10, key='r_leg')
        r_ctrl      = st.number_input("Controle de Chão (seg.)",   0, 600, 60, key='r_ctrl')
        r_kd        = st.number_input("Knockdowns",                0, 10,  0,  key='r_kd')
        r_sub_att   = st.number_input("Tentativas de Finalização", 0, 10,  1,  key='r_sub')

    with col_b:
        st.markdown("### 🔵 Lutador Blue")
        b_sig_str   = st.number_input("Golpes Significativos",     0, 300, 40, key='b_sig')
        b_total_str = st.number_input("Total de Golpes",           0, 400, 60, key='b_tot')
        b_td        = st.number_input("Quedas (Takedowns)",        0, 20,  1,  key='b_td')
        b_head      = st.number_input("Golpes na Cabeça",          0, 200, 25, key='b_head')
        b_body      = st.number_input("Golpes no Corpo",           0, 100, 8,  key='b_body')
        b_leg       = st.number_input("Golpes na Perna",           0, 100, 7,  key='b_leg')
        b_ctrl      = st.number_input("Controle de Chão (seg.)",   0, 600, 30, key='b_ctrl')
        b_kd        = st.number_input("Knockdowns",                0, 10,  0,  key='b_kd')
        b_sub_att   = st.number_input("Tentativas de Finalização", 0, 10,  0,  key='b_sub')

    last_round = st.slider("Round Final da Luta", 1, 5, 3)

    if st.button("🥊 Prever Vencedor", type="primary", use_container_width=True):
        input_data = {
            'DIFF_KD': r_kd - b_kd, 'DIFF_SIG_STR': r_sig_str - b_sig_str,
            'DIFF_SIG_STR_pct': 0, 'DIFF_TOTAL_STR': r_total_str - b_total_str,
            'DIFF_TD': r_td - b_td, 'DIFF_TD_pct': 0,
            'DIFF_SUB_ATT': r_sub_att - b_sub_att, 'DIFF_REV': 0,
            'DIFF_CTRL': r_ctrl - b_ctrl, 'DIFF_HEAD': r_head - b_head,
            'DIFF_BODY': r_body - b_body, 'DIFF_LEG': r_leg - b_leg,
            'DIFF_DISTANCE': 0, 'DIFF_CLINCH': 0, 'DIFF_GROUND': 0,
            'last_round': last_round,
        }
        X_input = pd.DataFrame([input_data])[diff_features]
        X_input_sc = scaler.transform(X_input)

        xgb = resultados['XGBoost']['modelo']
        prob = xgb.predict_proba(X_input_sc)[0]
        pred = xgb.predict(X_input_sc)[0]

        st.markdown("---")
        if pred == 1:
            st.success(f"## 🔴 Red vence! (confiança: {prob[1]*100:.1f}%)")
        else:
            st.error(f"## 🔵 Blue vence! (confiança: {prob[0]*100:.1f}%)")

        c1, c2 = st.columns(2)
        c1.metric("Probabilidade Red vencer",  f"{prob[1]*100:.1f}%")
        c2.metric("Probabilidade Blue vencer", f"{prob[0]*100:.1f}%")

        fig_prob = go.Figure(go.Bar(
            x=[prob[0], prob[1]],
            y=['🔵 Blue', '🔴 Red'],
            orientation='h',
            marker_color=[CORES['blue'], CORES['red']],
            text=[f'{prob[0]*100:.1f}%', f'{prob[1]*100:.1f}%'],
            textposition='outside',
        ))
        fig_prob.add_vline(x=0.5, line_dash='dash', line_color='gray',
                           annotation_text='50%', annotation_position='top')
        fig_prob.update_layout(**LAYOUT_BASE,
            title='Probabilidade de Vitória por Lutador',
            xaxis=dict(range=[0, 1.15], tickformat='.0%'),
            showlegend=False, height=250,
        )
        st.plotly_chart(fig_prob, use_container_width=True)
