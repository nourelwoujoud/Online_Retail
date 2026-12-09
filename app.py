"""
Application Streamlit : Segmentation clients, Online Retail

L'application lit uniquement les fichiers du dossier data/ (exportés par le notebook).
Lancement :  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

st.set_page_config(page_title="Segmentation clients – Online Retail", page_icon="🛍️", layout="wide")

DATA = Path(__file__).parent / "data"
FEATS = ["R_z", "F_z", "M_z"]  # RFM : log + standardisation (exporté par le notebook)

# ---------------------------------------------------------------- palette
INK, MUTED, LINE, BG = "#0F172A", "#64748B", "#E2E8F0", "#F8FAFC"
TEAL, GREY, AMBER = "#0F766E", "#CBD5E1", "#D97706"

SEG_ORDER = ["Champions", "Fidèles", "Occasionnels", "Endormis"]
SEG_COLORS = {"Champions": "#0F766E", "Fidèles": "#2563EB", "Occasionnels": "#D97706", "Endormis": "#94A3B8"}
ACTIONS = {
    "Champions": "Les récompenser : programme VIP, accès anticipé aux nouveautés, service dédié.",
    "Fidèles": "Les développer : offres de montée en gamme, ventes croisées, programme de points.",
    "Occasionnels": "Les convertir en clients réguliers : offre sur le 2ᵉ achat, rappels après achat.",
    "Endormis": "Les réactiver : campagne de relance avec remise limitée dans le temps.",
}

# ---------------------------------------------------------------- thème Plotly commun à tous les graphiques
_tpl = go.layout.Template(pio.templates["plotly_white"])
_tpl.layout.update(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color="#334155", size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[TEAL, "#2563EB", AMBER, "#94A3B8", "#7C3AED", "#DB2777"],
    xaxis=dict(gridcolor="#EEF2F6", linecolor=GREY, zeroline=False),
    yaxis=dict(gridcolor="#EEF2F6", linecolor="rgba(0,0,0,0)", zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor=INK, font_color="white", bordercolor=INK),
)
pio.templates["app"] = _tpl
pio.templates.default = "app"

# ---------------------------------------------------------------- style de la page (CSS)
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp input {
    font-family: 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif;
}
.stApp { background: #F8FAFC; }
.ct, .seg, .res, .callout, .brand, .ph, .hero { font-family: 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 1200px; padding-top: 2.2rem; padding-bottom: 3rem; }

/* barre latérale */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
.brand { display: flex; align-items: center; gap: .75rem; margin: .4rem 0 1.4rem; }
.brand .logo { width: 40px; height: 40px; border-radius: 11px; background: #0F766E; display: flex; align-items: center; justify-content: center; }
.brand .bt { font-weight: 700; font-size: 1.05rem; color: #0F172A; line-height: 1.2; }
.brand .bs { font-size: .8rem; color: #64748B; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: .2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label { padding: .55rem .85rem; border-radius: 10px; width: 100%; cursor: pointer; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #F1F5F9; }
section[data-testid="stSidebar"] div[role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #0F766E; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #FFFFFF; font-weight: 600; }

/* en-têtes de page */
.ph { margin-bottom: 1.4rem; }
.ph h1 { font-size: 1.75rem; font-weight: 700; color: #0F172A; letter-spacing: -.02em; margin: 0; padding: 0; }
.ph p { color: #64748B; margin: .35rem 0 0; font-size: .98rem; }
.hero { background: #0F172A; border-radius: 18px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem; }
.hero .eyebrow { color: #5EEAD4; font-size: .78rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; }
.hero h1 { color: #FFFFFF; font-size: 2.1rem; font-weight: 700; letter-spacing: -.02em; margin: .5rem 0 .8rem; padding: 0; line-height: 1.2; }
.hero p { color: #CBD5E1; font-size: 1.02rem; max-width: 46rem; margin: 0 0 1.2rem; line-height: 1.55; }
.hero .pill { display: inline-block; padding: .28rem .8rem; border-radius: 999px; background: rgba(255,255,255,.1); color: #E2E8F0; font-size: .82rem; margin-right: .45rem; }

/* cartes */
[class*="st-key-card"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 1.1rem 1.3rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.ct { font-weight: 600; color: #0F172A; font-size: 1rem; margin-bottom: .35rem; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: .9rem 1rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
[data-testid="stMetricLabel"] p { font-size: .68rem; text-transform: uppercase; letter-spacing: .02em; color: #64748B; font-weight: 600; }
[data-testid="stMetricValue"] { font-weight: 700; color: #0F172A; }

/* onglets */
.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { height: 2.7rem; padding: 0 1.1rem; }
.stTabs [data-baseweb="tab"] p { color: #64748B; font-weight: 500; }
.stTabs [aria-selected="true"] p { color: #0F766E; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #0F766E; height: 3px; }
.stTabs [data-baseweb="tab-border"] { background-color: transparent; }

/* boutons */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] { background-color: #0F766E; border-color: #0F766E; border-radius: 10px; font-weight: 600; }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background-color: #115E59; border-color: #115E59; }

/* fiches segments */
.seg { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 1.1rem 1.2rem; min-height: 19rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.seg .sh { display: flex; align-items: center; gap: .55rem; font-weight: 700; color: #0F172A; font-size: 1.05rem; }
.seg .dot { width: 11px; height: 11px; border-radius: 50%; background: var(--c); display: inline-block; }
.seg .sn { color: #64748B; font-size: .85rem; margin: .25rem 0 .8rem; }
.seg .bar { height: 6px; background: #EEF2F6; border-radius: 99px; margin-bottom: .25rem; }
.seg .bar i { display: block; height: 100%; background: var(--c); border-radius: 99px; }
.seg .bl { color: #64748B; font-size: .78rem; margin-bottom: .8rem; }
.seg .sm { display: grid; grid-template-columns: repeat(3, 1fr); gap: .4rem; margin-bottom: .9rem; }
.seg .sm small { display: block; color: #64748B; font-size: .74rem; }
.seg .sm b { color: #0F172A; font-size: .98rem; }
.seg p { color: #475569; font-size: .86rem; line-height: 1.45; margin: 0; }

/* résultat de la démo + encadré */
.res { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.3rem 1.5rem; }
.res .tag { display: inline-flex; align-items: center; gap: .45rem; font-size: .76rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #64748B; }
.res .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--c); display: inline-block; }
.res h2 { margin: .4rem 0 .5rem; padding: 0; font-size: 1.9rem; font-weight: 700; color: #0F172A; letter-spacing: -.02em; }
.res p { color: #475569; margin: 0; line-height: 1.5; }
.callout { background: #F0FDFA; border: 1px solid #99F6E4; border-radius: 12px; padding: 1rem 1.2rem; color: #134E4A; line-height: 1.55; margin-top: .8rem; }
</style>
""",
    unsafe_allow_html=True,
)

if not DATA.exists():
    st.error("Le dossier `data/` est introuvable. Dézippez `data.zip` (exporté par le notebook) à côté de `app.py`.")
    st.stop()


# ---------------------------------------------------------------- petits composants
def header(title, sub=None):
    st.markdown(f'<div class="ph"><h1>{title}</h1>' + (f"<p>{sub}</p>" if sub else "") + "</div>", unsafe_allow_html=True)


def card(name):
    return st.container(key=f"card_{name}")


def card_title(text):
    st.markdown(f'<div class="ct">{text}</div>', unsafe_allow_html=True)


def show(fig, key=None):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key)


# ---------------------------------------------------------------- chargement
@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


@st.cache_resource
def load_model():
    return joblib.load(DATA / "modele_kmeans.joblib")


def fr(x, d=0):
    """Nombre au format français : 1 234,5"""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def X_all():
    return load_csv("rfm_app.csv")[FEATS].to_numpy()


# ---------------------------------------------------------------- clustering (hyperparamètres modifiables)
@st.cache_data
def run_kmeans(k, n_init):
    return KMeans(n_clusters=k, n_init=n_init, random_state=42).fit_predict(X_all())


@st.cache_data
def run_dbscan(eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_all())


@st.cache_data
def run_cah(k):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_all())


def cluster_scores(labels):
    """Métriques hors bruit (étiquette -1)."""
    X, m = X_all(), labels != -1
    n = len(set(labels[m]))
    out = {"n": n, "bruit": (~m).mean() * 100, "sil": np.nan, "db": np.nan, "ch": np.nan}
    if n >= 2:
        out["sil"] = silhouette_score(X[m], labels[m])
        out["db"] = davies_bouldin_score(X[m], labels[m])
        out["ch"] = calinski_harabasz_score(X[m], labels[m])
    return out


def show_scores(labels):
    s = cluster_scores(labels)
    c = st.columns(5)
    c[0].metric("Clusters", s["n"])
    c[1].metric("Bruit", f"{fr(s['bruit'], 1)} %")
    c[2].metric("Silhouette", "–" if np.isnan(s["sil"]) else fr(s["sil"], 3))
    c[3].metric("Davies-Bouldin", "–" if np.isnan(s["db"]) else fr(s["db"], 3))
    c[4].metric("Calinski-Harabasz", "–" if np.isnan(s["ch"]) else fr(s["ch"], 0))


def pca_scatter(group, colors=None, order=None, height=440):
    d = load_csv("rfm_app.csv")[["CustomerID", "PC1", "PC2", "Recency", "Frequency", "Monetary"]].copy()
    d["Groupe"] = group
    fig = px.scatter(
        d, x="PC1", y="PC2", color="Groupe", opacity=0.65,
        color_discrete_map=colors, category_orders={"Groupe": order} if order else None,
        hover_data={"CustomerID": True, "Recency": True, "Frequency": True, "Monetary": ":.0f", "PC1": False, "PC2": False},
    )
    fig.update_traces(marker_size=5)
    fig.update_layout(height=height, margin=dict(t=10, b=10, l=10, r=10), legend=dict(title_text="", orientation="h", y=-0.2))
    return fig


def label_names(labels):
    return pd.Series(labels).map(lambda c: "Bruit" if c == -1 else f"Cluster {c}").to_numpy()


def cluster_colors(names):
    palette = px.colors.qualitative.Safe
    uniq = sorted(set(names) - {"Bruit"})
    cmap = {n: palette[i % len(palette)] for i, n in enumerate(uniq)}
    cmap["Bruit"] = "#94A3B8"
    return cmap, uniq + (["Bruit"] if "Bruit" in names else [])


def sizes_table(names):
    t = pd.Series(names).value_counts().rename_axis("Groupe").reset_index(name="Clients")
    t["% clients"] = (t["Clients"] / t["Clients"].sum() * 100).round(1)
    return t.sort_values("Groupe")


def score_curves(df, k_now):
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Silhouette (à maximiser)", "Davies-Bouldin (à minimiser)", "Calinski-Harabasz (à maximiser)"])
    for i, col in enumerate(["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"], start=1):
        fig.add_trace(go.Scatter(x=df["k"], y=df[col], mode="lines+markers", line_color=TEAL, showlegend=False), row=1, col=i)
        fig.add_vline(x=k_now, line_dash="dash", line_color=AMBER, row=1, col=i)
        fig.update_xaxes(title_text="k", dtick=1, row=1, col=i)
    fig.update_annotations(font_size=12, font_color=MUTED)
    fig.update_layout(height=290, margin=dict(t=40, b=10, l=10, r=10))
    return fig


# ---------------------------------------------------------------- navigation
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round">'
        '<path d="M5 20V12"/><path d="M12 20V5"/><path d="M19 20V9"/></svg></div>'
        '<div><div class="bt">Online Retail</div><div class="bs">Segmentation clients (RFM)</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", ["Contexte", "Exploration (EDA)", "Modélisation", "Segments", "Démo"], label_visibility="collapsed")
    st.divider()
    st.caption("Source : UCI Machine Learning Repository, Online Retail (ID 352).")

rfm = load_csv("rfm_app.csv")
present = [s for s in SEG_ORDER if s in set(rfm["Segment"])]


# ================================================================ 1. CONTEXTE
if page == "Contexte":
    st.markdown(
        '<div class="hero"><div class="eyebrow">Problématique</div>'
        "<h1>Segmentation des clients d'un commerce en ligne</h1>"
        "<p>Peut-on identifier des groupes de clients ayant des comportements d'achat similaires à partir de leur historique de transactions ?</p>"
        '<span class="pill">RFM</span><span class="pill">K-Means</span><span class="pill">DBSCAN</span><span class="pill">CAH (Ward)</span></div>',
        unsafe_allow_html=True,
    )

    bilan = load_csv("bilan_nettoyage.csv")
    brut, propre = int(bilan["Lignes restantes"].iloc[0]), int(bilan["Lignes restantes"].iloc[-1])
    champ = rfm[rfm["Segment"] == "Champions"]

    c = st.columns(4)
    c[0].metric("Clients segmentés", fr(len(rfm)))
    c[1].metric("Lignes conservées", fr(propre), help=f"Sur {fr(brut)} lignes brutes")
    c[2].metric("Champions : % des clients", f"{fr(len(champ) / len(rfm) * 100, 1)} %")
    c[3].metric("Champions : % du CA", f"{fr(champ['Monetary'].sum() / rfm['Monetary'].sum() * 100, 1)} %")

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        with card("obj"):
            card_title("Objectifs")
            st.markdown(
                "- Nettoyer les transactions et construire les indicateurs **RFM** (Récence, Fréquence, Montant) pour chaque client.\n"
                "- Comparer trois algorithmes : **K-Means**, **DBSCAN** et **CAH (Ward)**.\n"
                "- Interpréter les segments et en tirer des actions marketing."
            )
    with c2:
        with card("app"):
            card_title("Dans cette application")
            st.markdown(
                "- **Exploration (EDA)** : ventes et effet du nettoyage.\n"
                "- **Modélisation** : modifiez les hyperparamètres (`k`, `eps`, `min_samples`) et observez les scores.\n"
                "- **Segments** : profil de chaque segment et action recommandée.\n"
                "- **Démo** : saisissez R, F, M d'un client pour connaître son segment."
            )

# ================================================================ 2. EDA
elif page == "Exploration (EDA)":
    header("Exploration des données", "Toutes les ventes ci-dessous sont calculées après nettoyage, pour les clients identifiés uniquement.")
    t_ventes, t_net = st.tabs(["Ventes", "Nettoyage"])

    with t_ventes:
        vm = load_csv("ventes_mensuelles.csv")
        inc = vm[~vm["Mois_complet"]]
        st.write("")
        c1, c2 = st.columns(2)

        with c1, card("ca"):
            card_title("Chiffre d'affaires mensuel (£)")
            fig = go.Figure(go.Scatter(x=vm["Mois"], y=vm["CA"], mode="lines+markers", line=dict(color=TEAL, width=3), marker=dict(size=7), name="CA"))
            if len(inc):
                fig.add_trace(go.Scatter(x=inc["Mois"], y=inc["CA"], mode="markers", marker=dict(size=13, color=AMBER), name="Mois incomplet"))
            fig.update_layout(height=330, margin=dict(t=10, b=10, l=10, r=10), yaxis_title="£", legend=dict(orientation="h", y=-0.18))
            show(fig, key="ch_ca")

        with c2, card("tr"):
            card_title("Transactions par mois (factures uniques)")
            vm["Statut"] = np.where(vm["Mois_complet"], "Mois complet", "Mois incomplet")
            fig = px.bar(vm, x="Mois", y="Transactions", color="Statut", color_discrete_map={"Mois complet": TEAL, "Mois incomplet": GREY})
            fig.update_layout(height=330, margin=dict(t=10, b=10, l=10, r=10), xaxis_title="", legend=dict(orientation="h", y=-0.18, title_text=""))
            show(fig, key="ch_tr")

        if len(inc):
            st.caption(f"Le dernier mois ({inc['Mois'].iloc[0]}) est incomplet : les données s'arrêtent au 9 décembre 2011. La baisse n'est pas une chute réelle des ventes.")

        c3, c4 = st.columns(2)
        with c3, card("prod"):
            card_title("Top 10 des produits par chiffre d'affaires")
            tp = load_csv("top_produits.csv").sort_values("CA")
            fig = px.bar(tp, x="CA", y="Produit", orientation="h", color_discrete_sequence=[TEAL])
            fig.update_traces(texttemplate="%{x:,.0f} £", textposition="outside", cliponaxis=False)
            fig.update_layout(height=420, margin=dict(t=10, b=10, l=10, r=70), xaxis_title="£", yaxis_title="")
            show(fig, key="ch_prod")

        with c4, card("pays"):
            card_title("Top 10 des pays par chiffre d'affaires")
            tpa = load_csv("top_pays.csv")
            if st.checkbox("Masquer le Royaume-Uni pour mieux voir les autres pays"):
                tpa = tpa[tpa["Pays"] != "United Kingdom"]
            fig = px.bar(tpa.sort_values("CA"), x="CA", y="Pays", orientation="h", color_discrete_sequence=[TEAL])
            fig.update_traces(texttemplate="%{x:,.0f} £", textposition="outside", cliponaxis=False)
            fig.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=70), xaxis_title="£", yaxis_title="")
            show(fig, key="ch_pays")

    with t_net:
        bilan = load_csv("bilan_nettoyage.csv")
        brut, propre = int(bilan["Lignes restantes"].iloc[0]), int(bilan["Lignes restantes"].iloc[-1])
        st.write("")
        c = st.columns(3)
        c[0].metric("Lignes brutes", fr(brut))
        c[1].metric("Lignes après nettoyage", fr(propre))
        c[2].metric("Part conservée", f"{fr(propre / brut * 100, 1)} %")
        st.write("")
        c1, c2 = st.columns(2)
        with c1, card("bilan"):
            card_title("Bilan du nettoyage")
            st.dataframe(bilan, hide_index=True)
        with c2, card("pertes"):
            card_title("Lignes supprimées par étape")
            steps = bilan.iloc[1:]
            fig = px.bar(steps, x="Lignes supprimées", y="Étape", orientation="h", color_discrete_sequence=[TEAL])
            fig.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10), yaxis=dict(autorange="reversed"), yaxis_title="")
            show(fig, key="ch_pertes")
        st.caption("La plus grosse perte vient des lignes sans identifiant client : elles ne peuvent pas être rattachées à un client pour le RFM.")

# ================================================================ 3. MODELISATION
elif page == "Modélisation":
    header("Modélisation", f"Les modèles sont recalculés sur les {fr(len(rfm))} clients RFM (log + standardisation) avec les hyperparamètres que vous choisissez.")
    t_km, t_db, t_cah, t_cmp = st.tabs(["K-Means", "DBSCAN", "CAH (Ward)", "Comparaison"])

    with t_km:
        st.write("")
        with card("km_params"):
            c1, c2 = st.columns(2)
            k = c1.slider("Nombre de clusters (k)", 2, 8, 4, key="k_km")
            n_init = c2.select_slider("Initialisations (n_init)", options=[1, 5, 10, 20], value=20)
        st.write("")
        with card("km_curves"):
            card_title("Choix de k")
            show(score_curves(load_csv("scores_kmeans.csv"), k), key="curves_km")
            st.caption("Courbes calculées sur l'ensemble d'apprentissage, comme dans le rapport. Les scores ci-dessous portent sur tous les clients : de légères différences sont normales.")
        st.write("")
        lab = run_kmeans(k, n_init)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        st.write("")
        left, right = st.columns([2, 1])
        with left, card("km_scatter"):
            card_title("Clusters dans le plan PCA")
            show(pca_scatter(names, cmap, order), key="scatter_km")
        with right, card("km_sizes"):
            card_title("Taille des clusters")
            st.dataframe(sizes_table(names), hide_index=True)
        st.caption("Les métriques favorisent k = 2 (clients actifs contre inactifs). k = 4 est retenu car il donne quatre profils exploitables pour le marketing.")

    with t_db:
        st.write("")
        with card("db_params"):
            c1, c2 = st.columns(2)
            eps = c1.slider("eps (rayon du voisinage)", 0.10, 1.50, 0.65, 0.05)
            ms = c2.slider("min_samples", 3, 30, 5)
        st.write("")
        lab = run_dbscan(round(eps, 2), ms)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        sz = sizes_table(names)
        st.write("")
        left, right = st.columns([2, 1])
        with left, card("db_scatter"):
            card_title("Clusters dans le plan PCA")
            show(pca_scatter(names, cmap, order), key="scatter_db")
        with right, card("db_sizes"):
            card_title("Taille des clusters")
            st.dataframe(sz, hide_index=True)
        if sz["% clients"].max() > 95:
            st.warning("Un seul cluster contient plus de 95 % des clients : DBSCAN n'a pas segmenté la clientèle, il a isolé quelques clients extrêmes. Un bon score de silhouette est alors trompeur.")
        with st.expander("Meilleures combinaisons de la grille (eps × min_samples)"):
            g = load_csv("grille_dbscan.csv").dropna(subset=["Silhouette"]).sort_values("Silhouette", ascending=False).head(10)
            st.dataframe(g.round(3), hide_index=True)

    with t_cah:
        st.write("")
        with card("cah_params"):
            k = st.slider("Nombre de clusters (k)", 2, 8, 4, key="k_cah")
        st.write("")
        with card("cah_curves"):
            card_title("Choix de k")
            show(score_curves(load_csv("scores_cah.csv"), k), key="curves_cah")
        st.write("")
        lab = run_cah(k)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        st.write("")
        left, right = st.columns([2, 1])
        with left, card("cah_scatter"):
            card_title("Clusters dans le plan PCA")
            show(pca_scatter(names, cmap, order), key="scatter_cah")
        with right, card("cah_sizes"):
            card_title("Taille des clusters")
            st.dataframe(sizes_table(names), hide_index=True)

    with t_cmp:
        st.write("")
        with card("cmp"):
            card_title("Comparaison des trois modèles")
            comp = load_csv("comparaison_modeles.csv", index_col=0)
            st.dataframe(comp.style.format("{:,.2f}", na_rep="–"))
        st.markdown(
            '<div class="callout"><b>Modèle retenu : K-Means (k = 4).</b> Le meilleur score n\'est pas le meilleur modèle : '
            "DBSCAN obtient la meilleure silhouette mais un seul cluster contient 99 % des clients. "
            "K-Means donne les segments les plus exploitables et les plus stables.</div>",
            unsafe_allow_html=True,
        )

# ================================================================ 4. SEGMENTS
elif page == "Segments":
    header("Segments clients", "Résultat du modèle retenu : K-Means, k = 4.")

    prof = rfm.groupby("Segment").agg(
        Clients=("CustomerID", "count"), Récence=("Recency", "median"),
        Fréquence=("Frequency", "median"), Montant=("Monetary", "median"), CA_total=("Monetary", "sum"),
    ).loc[present]
    prof["% clients"] = prof["Clients"] / prof["Clients"].sum() * 100
    prof["% CA"] = prof["CA_total"] / prof["CA_total"].sum() * 100

    cols = st.columns(len(present))
    for col, s in zip(cols, present):
        r = prof.loc[s]
        col.markdown(
            f'<div class="seg" style="--c:{SEG_COLORS[s]}">'
            f'<div class="sh"><span class="dot"></span>{s}</div>'
            f'<div class="sn">{fr(r["Clients"])} clients ({fr(r["% clients"], 1)} %)</div>'
            f'<div class="bar"><i style="width:{r["% CA"]:.1f}%"></i></div>'
            f'<div class="bl">{fr(r["% CA"], 1)} % du chiffre d\'affaires</div>'
            f'<div class="sm"><div><small>Récence</small><b>{fr(r["Récence"])} j</b></div>'
            f'<div><small>Fréquence</small><b>{fr(r["Fréquence"])}</b></div>'
            f'<div><small>Montant</small><b>{fr(r["Montant"])} £</b></div></div>'
            f'<p>{ACTIONS[s]}</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns(2)
    with c1, card("seg_bar"):
        card_title("Part des clients et du chiffre d'affaires")
        w = prof[["% clients", "% CA"]].reset_index().melt(id_vars="Segment", var_name="Indicateur", value_name="%")
        fig = px.bar(w, x="Segment", y="%", color="Indicateur", barmode="group",
                     category_orders={"Segment": present}, color_discrete_sequence=[GREY, TEAL])
        fig.update_layout(height=420, margin=dict(t=10, b=10, l=10, r=10), xaxis_title="", legend=dict(title_text="", orientation="h", y=-0.12))
        show(fig, key="seg_bar")
    with c2, card("seg_pca"):
        card_title("Segments dans le plan PCA")
        show(pca_scatter(rfm["Segment"], SEG_COLORS, present, height=420), key="scatter_seg")

    with st.expander("Voir le tableau détaillé des segments"):
        det = prof.reset_index().rename(columns={"CA_total": "CA total (£)"})
        st.dataframe(
            det, hide_index=True,
            column_config={
                "Récence": st.column_config.NumberColumn(format="%.0f"),
                "Fréquence": st.column_config.NumberColumn(format="%.0f"),
                "Montant": st.column_config.NumberColumn(format="%.0f"),
                "CA total (£)": st.column_config.NumberColumn(format="%.0f"),
                "% clients": st.column_config.NumberColumn(format="%.1f"),
                "% CA": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption("Récence, Fréquence et Montant : valeurs médianes par segment.")

    st.write("")
    with card("seg_list"):
        card_title("Liste des clients d'un segment")
        seg = st.selectbox("Segment", present)
        sub = rfm[rfm["Segment"] == seg].sort_values("Monetary", ascending=False)[["CustomerID", "Recency", "Frequency", "Monetary"]]
        st.dataframe(sub.head(50), hide_index=True)
        st.download_button(f"Télécharger les {fr(len(sub))} clients ({seg})", sub.to_csv(index=False).encode("utf-8"),
                           file_name=f"clients_{seg.lower()}.csv", mime="text/csv")

# ================================================================ 5. DEMO
else:
    try:
        b = load_model()
        km, scaler, remap, noms = b["kmeans"], b["scaler"], b["remap"], b["noms"]
    except Exception as e:
        st.error(f"Impossible de charger le modèle retenu : {e}")
        st.stop()
    header("Démo : dans quel segment est ce client ?",
           f"Modèle retenu : K-Means (k = {km.n_clusters}). Saisissez les trois indicateurs RFM d'un client. Date de référence : 1er décembre 2011.")

    with card("form"):
        with st.form("demo", border=False):
            c = st.columns(3)
            R = c[0].number_input("Récence (jours depuis le dernier achat)", min_value=1, max_value=400, value=30)
            F = c[1].number_input("Fréquence (nombre de factures)", min_value=1, max_value=250, value=3)
            M = c[2].number_input("Montant total dépensé (£)", min_value=1.0, max_value=300000.0, value=800.0, step=50.0)
            go_btn = st.form_submit_button("Trouver le segment", type="primary")

    if go_btn:
        x = pd.DataFrame([[R, F, M]], columns=["Recency", "Frequency", "Monetary"])
        xs = scaler.transform(np.log1p(x))              # même transformation que l'entraînement
        seg = noms[int(remap[int(km.predict(xs)[0])])]   # prédiction du modèle K-Means retenu
        dist = km.transform(xs)[0]                       # distance aux centres des segments

        st.write("")
        left, right = st.columns(2)
        with left:
            st.markdown(
                f'<div class="res" style="--c:{SEG_COLORS.get(seg, GREY)}"><span class="tag"><span class="dot"></span>Segment prédit</span>'
                f"<h2>{seg}</h2><p>{ACTIONS.get(seg, '')}</p></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            with card("cmp_client"):
                med = rfm[rfm["Segment"] == seg][["Recency", "Frequency", "Monetary"]].median()
                st.dataframe(pd.DataFrame({
                    "Indicateur": ["Récence (jours)", "Fréquence (factures)", "Montant (£)"],
                    "Ce client": [R, F, M],
                    f"Médiane du segment {seg}": med.round(0).to_numpy(),
                }), hide_index=True)
        with right, card("prox"):
            card_title("Proximité aux segments")
            prox = pd.DataFrame({"Segment": [noms[int(remap[i])] for i in range(len(dist))], "Distance": dist}).sort_values("Distance", ascending=False)
            fig = go.Figure(go.Bar(
                x=prox["Distance"], y=prox["Segment"], orientation="h",
                marker_color=[SEG_COLORS.get(s, GREY) for s in prox["Segment"]],
                marker_opacity=[1 if s == seg else 0.4 for s in prox["Segment"]],
                text=prox["Distance"].round(2), textposition="outside", cliponaxis=False,
            ))
            fig.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=40), xaxis_title="Distance au centre du segment", yaxis_title="")
            show(fig, key="ch_prox")
            st.caption("Plus la barre est courte, plus le client est proche du centre du segment.")

    with st.expander("Conditions d'utilisation du modèle"):
        st.markdown(
            "- Le RFM doit être **recalculé régulièrement** (la récence dépend de la date de référence).\n"
            "- Le modèle doit être **ré-entraîné périodiquement** : les comportements d'achat évoluent.\n"
            "- Les nouvelles données doivent subir la **même transformation** : `log1p`, puis standardisation avec le même `scaler`.\n"
            "- Les segments découpent un continuum de comportements : ils servent à orienter l'action marketing, pas à classer chaque client de façon stricte.\n"
            "- Les clients sans identifiant ne peuvent pas être segmentés."
        )
