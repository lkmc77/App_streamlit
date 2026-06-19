"""
RFM Studio — Segmentation Client
Lancer : streamlit run app_v4.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# ────────────────────────────────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="RFM Studio", page_icon="🧭", layout="wide")

SEGMENT_NAMES = {0: 'Occasionnel', 1: 'A risque', 2: 'Fidele', 3: 'Premium'}

SEGMENT_INFO = {
    'Fidele':      {'couleur': '#7A4F2B', 'fond': '#EFE3D3', 'texte': "Achats frequents et recents. Le noyau le plus precieux de la clientele."},
    'Premium':     {'couleur': '#A06A35', 'fond': '#F1E6D6', 'texte': "Client actif avec un panier eleve. Cible naturelle pour des offres premium."},
    'Occasionnel': {'couleur': '#C9A063', 'fond': '#F6EEDF', 'texte': "Achete ponctuellement. Bon potentiel d'activation avec la bonne offre."},
    'A risque':    {'couleur': '#8C5A3C', 'fond': '#EDE0D0', 'texte': "Inactif depuis longtemps. Une relance ciblee est recommandee rapidement."},
}

# ────────────────────────────────────────────────────────────────────────────
# STYLE — thème beige / marron
# ────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background-color: #F5EFE3; }
h1, h2, h3, h4, h5, p, span, label, .stCaption { color: #4A3623 !important; }
.segment-tile {
    padding: 22px 24px;
    border-radius: 16px;
    text-align: left;
    border: 1px solid #DCCBA8;
}
.segment-tile h3 { margin: 0 0 4px 0; font-size: 17px; font-weight: 700; }
.segment-tile .count { font-size: 30px; font-weight: 800; margin: 6px 0 2px 0; }
.segment-tile .sub { font-size: 12px; opacity: 0.75; }
.thin-divider { border-top: 1px solid #DCCBA8; margin: 28px 0; }
.result-box {
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #DCCBA8;
}
.result-box .seg-title { font-size: 26px; font-weight: 800; margin-bottom: 6px; }
.result-box p { font-size: 14px; opacity: 0.9; }
section[data-testid="stSidebar"] { background-color: #EBDFC8; }
section[data-testid="stSidebar"] * { color: #4A3623 !important; }
div[data-testid="stDataFrame"] { border: 1px solid #DCCBA8; border-radius: 10px; }
button[kind="primary"] { background-color: #7A4F2B !important; border: none !important; }
</style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# CHARGEMENT
# ────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load('kmeans_model.pkl'), joblib.load('scaler.pkl')

@st.cache_data
def load_data():
    df = pd.read_csv('rfm_result.csv', sep=';')
    df['Segment'] = df['Segment'].str.strip()
    return df

try:
    kmeans, scaler = load_model()
    rfm = load_data()
    ready = True
except FileNotFoundError:
    ready = False

# ────────────────────────────────────────────────────────────────────────────
# SIDEBAR — navigation
# ────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("### 🧭 RFM Studio")
st.sidebar.caption("Segmentation client par comportement d'achat")
page = st.sidebar.radio("", ["Vue d'ensemble", "Predire un client", "Explorer les donnees"], label_visibility="collapsed")

if not ready:
    st.error("Fichiers manquants : rfm_result.csv, kmeans_model.pkl, scaler.pkl")
    st.stop()

# ════════════════════════════════════════════════════════════════════════════
# PAGE — VUE D'ENSEMBLE
# ════════════════════════════════════════════════════════════════════════════
if page == "Vue d'ensemble":
    st.markdown("# Vue d'ensemble")
    st.caption("Repartition des clients selon leur comportement Recency, Frequency, Monetary")

    total = len(rfm)
    cols = st.columns(4)
    for col, (seg, info) in zip(cols, SEGMENT_INFO.items()):
        n = (rfm['Segment'] == seg).sum()
        pct = n / total * 100
        with col:
            st.markdown(f"""
            <div class="segment-tile" style="background:{info['fond']}; color:{info['couleur']}">
                <h3 style="color:{info['couleur']}">{seg}</h3>
                <p class="count" style="color:{info['couleur']}">{n}</p>
                <p class="sub" style="color:{info['couleur']}">{pct:.1f}% du total</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="thin-divider"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("##### Nombre de clients par segment")
        counts = rfm['Segment'].value_counts().reindex(SEGMENT_INFO.keys())
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor('#F5EFE3')
        ax.set_facecolor('#F5EFE3')
        bars = ax.barh(counts.index, counts.values,
                        color=[SEGMENT_INFO[s]['couleur'] for s in counts.index])
        ax.invert_yaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#DCCBA8')
        ax.spines['left'].set_color('#DCCBA8')
        ax.tick_params(colors='#4A3623')
        for i, v in enumerate(counts.values):
            ax.text(v + total*0.01, i, str(v), va='center', fontsize=9, color='#4A3623')
        st.pyplot(fig)
        plt.close()

    with c2:
        st.markdown("##### Moyennes par segment")
        summary = rfm.groupby('Segment')[['Recency','Frequency','Monetary']].mean().round(0)
        summary = summary.reindex(SEGMENT_INFO.keys())
        st.dataframe(
            summary.style.format({"Recency": "{:.0f} j", "Frequency": "{:.0f}", "Monetary": "{:.0f} £"})
                         .background_gradient(cmap='YlOrBr', subset=['Monetary']),
            use_container_width=True
        )

    st.markdown('<div class="thin-divider"></div>', unsafe_allow_html=True)
    st.markdown("##### Description des segments")
    for seg, info in SEGMENT_INFO.items():
        st.markdown(f"**{seg}** — {info['texte']}")

# ════════════════════════════════════════════════════════════════════════════
# PAGE — PREDICTION
# ════════════════════════════════════════════════════════════════════════════
elif page == "Predire un client":
    st.markdown("# Predire un client")
    st.caption("Renseigne les valeurs RFM d'un client pour connaitre son segment")

    c1, c2, c3 = st.columns(3)
    with c1:
        recency = st.number_input("Recency (jours)", min_value=1, max_value=500, value=30)
    with c2:
        frequency = st.number_input("Frequency (commandes)", min_value=1, max_value=300, value=5)
    with c3:
        monetary = st.number_input("Monetary (£)", min_value=1.0, max_value=300000.0, value=500.0, step=50.0)

    if st.button("Lancer la prediction", type="primary"):
        sample = scaler.transform(np.array([[recency, frequency, monetary]]))
        cluster = int(kmeans.predict(sample)[0])
        segment = SEGMENT_NAMES[cluster]
        info = SEGMENT_INFO[segment]

        st.markdown('<div class="thin-divider"></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-box" style="background:{info['fond']}; color:{info['couleur']}">
            <p class="sub" style="margin:0; color:{info['couleur']}">Segment predit</p>
            <p class="seg-title" style="color:{info['couleur']}">{segment}</p>
            <p style="color:{info['couleur']}">{info['texte']}</p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("Comparer avec les moyennes des segments"):
            means = rfm.groupby('Segment')[['Recency','Frequency','Monetary']].mean().round(0)
            means = means.reindex(SEGMENT_INFO.keys())
            means.loc['Ce client'] = [recency, frequency, monetary]
            st.dataframe(means, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE — EXPLORER
# ════════════════════════════════════════════════════════════════════════════
elif page == "Explorer les donnees":
    st.markdown("# Explorer les donnees")
    st.caption("Filtre et visualise la base clients segmentee")

    filtre = st.multiselect("Segments", list(SEGMENT_INFO.keys()), default=list(SEGMENT_INFO.keys()))
    sous = rfm[rfm['Segment'].isin(filtre)]
    st.caption(f"{len(sous):,} clients affiches")

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor('#F5EFE3')
    ax.set_facecolor('#F5EFE3')
    for seg, grp in sous.groupby('Segment'):
        ax.scatter(grp['Recency'], grp['Monetary'].clip(upper=30000),
                   label=seg, alpha=0.6, s=16, color=SEGMENT_INFO[seg]['couleur'])
    ax.set_xlabel("Recency (jours)", color='#4A3623')
    ax.set_ylabel("Monetary (£, plafonne pour lisibilite)", color='#4A3623')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#DCCBA8')
    ax.spines['left'].set_color('#DCCBA8')
    ax.tick_params(colors='#4A3623')
    ax.legend(frameon=False, labelcolor='#4A3623')
    st.pyplot(fig)
    plt.close()

    st.dataframe(
        sous[['CustomerID','Recency','Frequency','Monetary','Segment']].round(1),
        use_container_width=True, height=350
    )

    csv = sous.to_csv(index=False, sep=';').encode('utf-8')
    st.download_button("Telecharger en CSV", csv, "clients_filtres.csv", "text/csv")
