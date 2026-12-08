"""
Application Streamlit : Segmentation clients, Online Retail (UCI 352).
Phase 6 CRISP-DM : déploiement et valorisation.

L'application lit uniquement les fichiers du dossier data/ (exportés par le notebook).
Lancement :  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

st.set_page_config(page_title="Segmentation clients – Online Retail", page_icon="🛍️", layout="wide")

DATA = Path(__file__).parent / "data"
FEATS = ["R_z", "F_z", "M_z"]  # RFM : log + standardisation (exporté par le notebook)
TEAL, GREY = "#0F766E", "#CBD5E1"

SEG_ORDER = ["Champions", "Fidèles", "Occasionnels", "Endormis"]
SEG_COLORS = {"Champions": "#0F766E", "Fidèles": "#2563EB", "Occasionnels": "#D97706", "Endormis": "#94A3B8"}
ACTIONS = {
    "Champions": "Les récompenser : programme VIP, accès anticipé aux nouveautés, service dédié.",
    "Fidèles": "Les développer : offres de montée en gamme, ventes croisées, programme de points.",
    "Occasionnels": "Les convertir en clients réguliers : offre sur le 2ᵉ achat, rappels après achat.",
    "Endormis": "Les réactiver : campagne de relance avec remise limitée dans le temps.",
}

if not DATA.exists():
    st.error("Le dossier `data/` est introuvable. Dézippez `data.zip` (exporté par le notebook) à côté de `app.py`.")
    st.stop()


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


def pca_scatter(group, colors=None, order=None):
    d = load_csv("rfm_app.csv")[["CustomerID", "PC1", "PC2", "Recency", "Frequency", "Monetary"]].copy()
    d["Groupe"] = group
    fig = px.scatter(
        d, x="PC1", y="PC2", color="Groupe", opacity=0.6, template="plotly_white",
        color_discrete_map=colors, category_orders={"Groupe": order} if order else None,
        hover_data={"CustomerID": True, "Recency": True, "Frequency": True, "Monetary": ":.0f", "PC1": False, "PC2": False},
    )
    fig.update_traces(marker_size=5)
    fig.update_layout(height=460, margin=dict(t=10, b=10), legend_title_text="")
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
        fig.add_vline(x=k_now, line_dash="dash", line_color="#D97706", row=1, col=i)
        fig.update_xaxes(title_text="k", dtick=1, row=1, col=i)
    fig.update_layout(template="plotly_white", height=300, margin=dict(t=40, b=10))
    return fig


# ---------------------------------------------------------------- navigation
st.sidebar.title("Online Retail")
st.sidebar.caption("Segmentation clients (RFM)")
page = st.sidebar.radio("Navigation", ["Contexte", "Exploration (EDA)", "Modélisation", "Segments", "Démo"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Source : UCI Machine Learning Repository, Online Retail (ID 352).")

rfm = load_csv("rfm_app.csv")
present = [s for s in SEG_ORDER if s in set(rfm["Segment"])]


# ================================================================ 1. CONTEXTE
if page == "Contexte":
    st.title("Segmentation des clients d'un commerce en ligne")
    st.caption("Projet n°4, clustering non supervisé, démarche CRISP-DM")

    st.info("**Problématique :** peut-on identifier des groupes de clients ayant des comportements d'achat similaires à partir de leur historique de transactions ?")

    bilan = load_csv("bilan_nettoyage.csv")
    brut, propre = int(bilan["Lignes restantes"].iloc[0]), int(bilan["Lignes restantes"].iloc[-1])
    champ = rfm[rfm["Segment"] == "Champions"]

    c = st.columns(4)
    c[0].metric("Clients segmentés", fr(len(rfm)))
    c[1].metric("Lignes de transactions", fr(propre), f"sur {fr(brut)} brutes", delta_color="off")
    c[2].metric("Champions (part des clients)", f"{fr(len(champ) / len(rfm) * 100, 1)} %")
    c[3].metric("Champions (part du CA)", f"{fr(champ['Monetary'].sum() / rfm['Monetary'].sum() * 100, 1)} %")

    st.subheader("Objectifs")
    st.markdown(
        "- Nettoyer les transactions et construire les indicateurs **RFM** (Récence, Fréquence, Montant) pour chaque client.\n"
        "- Comparer trois algorithmes : **K-Means**, **DBSCAN** et **CAH (Ward)**.\n"
        "- Interpréter les segments et en tirer des actions marketing."
    )
    st.subheader("Dans cette application")
    st.markdown(
        "- **Exploration (EDA)** : ventes, clients et effet du nettoyage.\n"
        "- **Modélisation** : modifiez les hyperparamètres (`k`, `eps`, `min_samples`) et observez les scores.\n"
        "- **Segments** : profil de chaque segment et action recommandée.\n"
        "- **Démo** : saisissez R, F, M d'un client pour connaître son segment."
    )

# ================================================================ 2. EDA
elif page == "Exploration (EDA)":
    st.title("Exploration des données")
    st.caption("Toutes les ventes ci-dessous sont calculées après nettoyage, pour les clients identifiés uniquement.")
    t_ventes, t_clients, t_net = st.tabs(["Ventes", "Clients", "Nettoyage"])

    with t_ventes:
        vm = load_csv("ventes_mensuelles.csv")
        inc = vm[~vm["Mois_complet"]]
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Chiffre d'affaires mensuel (£)**")
            fig = go.Figure(go.Scatter(x=vm["Mois"], y=vm["CA"], mode="lines+markers", line_color=TEAL, name="CA"))
            if len(inc):
                fig.add_trace(go.Scatter(x=inc["Mois"], y=inc["CA"], mode="markers", marker=dict(size=12, color="#D97706"), name="Mois incomplet"))
            fig.update_layout(template="plotly_white", height=340, margin=dict(t=10, b=10), yaxis_title="£", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig)

        with c2:
            st.markdown("**Transactions par mois (factures uniques)**")
            vm["Statut"] = np.where(vm["Mois_complet"], "Mois complet", "Mois incomplet")
            fig = px.bar(vm, x="Mois", y="Transactions", color="Statut", template="plotly_white",
                         color_discrete_map={"Mois complet": TEAL, "Mois incomplet": GREY})
            fig.update_layout(height=340, margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.2, title_text=""))
            st.plotly_chart(fig)

        if len(inc):
            st.caption(f"Le dernier mois ({inc['Mois'].iloc[0]}) est incomplet : les données s'arrêtent au 9 décembre 2011. La baisse n'est pas une chute réelle des ventes.")

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Top 10 des produits par chiffre d'affaires**")
            tp = load_csv("top_produits.csv").sort_values("CA")
            fig = px.bar(tp, x="CA", y="Produit", orientation="h", template="plotly_white", color_discrete_sequence=[TEAL])
            fig.update_traces(texttemplate="%{x:,.0f} £", textposition="outside", cliponaxis=False)
            fig.update_layout(height=420, margin=dict(t=10, b=10, r=60), xaxis_title="£", yaxis_title="")
            st.plotly_chart(fig)

        with c4:
            st.markdown("**Top 10 des pays par chiffre d'affaires**")
            tpa = load_csv("top_pays.csv")
            if st.checkbox("Masquer le Royaume-Uni pour mieux voir les autres pays"):
                tpa = tpa[tpa["Pays"] != "United Kingdom"]
            fig = px.bar(tpa.sort_values("CA"), x="CA", y="Pays", orientation="h", template="plotly_white", color_discrete_sequence=[TEAL])
            fig.update_traces(texttemplate="%{x:,.0f} £", textposition="outside", cliponaxis=False)
            fig.update_layout(height=420, margin=dict(t=10, b=10, r=60), xaxis_title="£", yaxis_title="")
            st.plotly_chart(fig)

    with t_clients:
        st.markdown("**Distribution des indicateurs RFM**")
        mode = st.radio("Valeurs affichées", ["Valeurs brutes", "Après transformation log"], horizontal=True)
        cols = st.columns(3)
        for col, (var, nom) in zip(cols, [("Recency", "Récence (jours)"), ("Frequency", "Fréquence (factures)"), ("Monetary", "Montant (£)")]):
            x = np.log1p(rfm[var]) if mode != "Valeurs brutes" else rfm[var]
            fig = px.histogram(x=x, nbins=40, template="plotly_white", color_discrete_sequence=[TEAL])
            fig.update_layout(height=300, margin=dict(t=30, b=10), title=nom, xaxis_title="", yaxis_title="Clients", showlegend=False)
            col.plotly_chart(fig)
        st.caption("Les trois indicateurs sont très asymétriques (quelques gros clients tirent l'échelle). La transformation log les rend plus symétriques avant le clustering.")

        st.markdown("**Corrélations entre indicateurs (après log et standardisation)**")
        corr = rfm[FEATS].corr()
        corr.index = corr.columns = ["Récence", "Fréquence", "Montant"]
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template="plotly_white")
        fig.update_layout(height=360, margin=dict(t=10, b=10))
        st.columns([1, 1])[0].plotly_chart(fig)
        st.caption("Fréquence et Montant sont fortement liés : les clients qui achètent souvent dépensent davantage. La Récence est liée négativement aux deux.")

    with t_net:
        bilan = load_csv("bilan_nettoyage.csv")
        brut, propre = int(bilan["Lignes restantes"].iloc[0]), int(bilan["Lignes restantes"].iloc[-1])
        c = st.columns(3)
        c[0].metric("Lignes brutes", fr(brut))
        c[1].metric("Lignes après nettoyage", fr(propre))
        c[2].metric("Part conservée", f"{fr(propre / brut * 100, 1)} %")
        st.dataframe(bilan, hide_index=True)
        steps = bilan.iloc[1:]
        fig = px.bar(steps, x="Lignes supprimées", y="Étape", orientation="h", template="plotly_white", color_discrete_sequence=[TEAL])
        fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed"), yaxis_title="")
        st.plotly_chart(fig)
        st.caption("La plus grosse perte vient des lignes sans identifiant client : elles ne peuvent pas être rattachées à un client pour le RFM.")

# ================================================================ 3. MODELISATION
elif page == "Modélisation":
    st.title("Modélisation")
    st.caption(f"Les modèles sont recalculés sur les {fr(len(rfm))} clients RFM (log + standardisation) avec les hyperparamètres que vous choisissez.")
    t_km, t_db, t_cah, t_cmp = st.tabs(["K-Means", "DBSCAN", "CAH (Ward)", "Comparaison"])

    with t_km:
        c1, c2 = st.columns(2)
        k = c1.slider("Nombre de clusters (k)", 2, 8, 4, key="k_km")
        n_init = c2.select_slider("Initialisations (n_init)", options=[1, 5, 10, 20], value=20)
        st.plotly_chart(score_curves(load_csv("scores_kmeans.csv"), k), key="curves_km")
        st.caption("Courbes calculées sur l'ensemble d'apprentissage, comme dans le rapport. Les scores ci-dessous portent sur tous les clients : de légères différences sont normales.")
        lab = run_kmeans(k, n_init)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        left, right = st.columns([2, 1])
        left.plotly_chart(pca_scatter(names, cmap, order), key="scatter_km")
        right.dataframe(sizes_table(names), hide_index=True)
        st.caption("Les métriques favorisent k = 2 (clients actifs contre inactifs). k = 4 est retenu car il donne quatre profils exploitables pour le marketing.")

    with t_db:
        c1, c2 = st.columns(2)
        eps = c1.slider("eps (rayon du voisinage)", 0.10, 1.50, 0.75, 0.05)
        ms = c2.slider("min_samples", 3, 30, 6)
        lab = run_dbscan(round(eps, 2), ms)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        sz = sizes_table(names)
        left, right = st.columns([2, 1])
        left.plotly_chart(pca_scatter(names, cmap, order), key="scatter_db")
        right.dataframe(sz, hide_index=True)
        if sz["% clients"].max() > 95:
            st.warning("Un seul cluster contient plus de 95 % des clients : DBSCAN n'a pas segmenté la clientèle, il a isolé quelques clients extrêmes. Un bon score de silhouette est alors trompeur.")
        with st.expander("Meilleures combinaisons de la grille (eps × min_samples)"):
            g = load_csv("grille_dbscan.csv").dropna(subset=["Silhouette"]).sort_values("Silhouette", ascending=False).head(10)
            st.dataframe(g.round(3), hide_index=True)

    with t_cah:
        k = st.slider("Nombre de clusters (k)", 2, 8, 4, key="k_cah")
        st.plotly_chart(score_curves(load_csv("scores_cah.csv"), k), key="curves_cah")
        lab = run_cah(k)
        show_scores(lab)
        names = label_names(lab)
        cmap, order = cluster_colors(names)
        left, right = st.columns([2, 1])
        left.plotly_chart(pca_scatter(names, cmap, order), key="scatter_cah")
        right.dataframe(sizes_table(names), hide_index=True)

    with t_cmp:
        comp = load_csv("comparaison_modeles.csv", index_col=0)
        st.dataframe(comp.style.format("{:,.2f}", na_rep="–"))
        st.success("**Modèle retenu : K-Means (k = 4).** Le meilleur score n'est pas le meilleur modèle : DBSCAN obtient la meilleure silhouette mais un seul cluster contient 99 % des clients. K-Means donne les segments les plus exploitables et les plus stables.")

# ================================================================ 4. SEGMENTS
elif page == "Segments":
    st.title("Segments clients (K-Means, k = 4)")

    prof = rfm.groupby("Segment").agg(
        Clients=("CustomerID", "count"), Récence=("Recency", "median"),
        Fréquence=("Frequency", "median"), Montant=("Monetary", "median"), CA_total=("Monetary", "sum"),
    ).loc[present]
    prof["% clients"] = prof["Clients"] / prof["Clients"].sum() * 100
    prof["% CA"] = prof["CA_total"] / prof["CA_total"].sum() * 100

    st.markdown("**Profil des segments** (médianes)")
    st.dataframe(prof.round(1).reset_index())

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Part des clients et du chiffre d'affaires**")
        w = prof[["% clients", "% CA"]].reset_index().melt(id_vars="Segment", var_name="Indicateur", value_name="%")
        fig = px.bar(w, x="Segment", y="%", color="Indicateur", barmode="group", template="plotly_white",
                     category_orders={"Segment": present}, color_discrete_sequence=[GREY, TEAL])
        fig.update_layout(height=340, margin=dict(t=10, b=10), xaxis_title="", legend_title_text="")
        st.plotly_chart(fig)
    with c2:
        st.markdown("**Profil moyen (standardisé)**")
        z = rfm.groupby("Segment")[FEATS].mean().loc[present]
        z.columns = ["Récence", "Fréquence", "Montant"]
        fig = px.imshow(z, text_auto=".2f", color_continuous_scale="RdBu_r", color_continuous_midpoint=0, template="plotly_white", aspect="auto")
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig)

    st.markdown("**Segments dans le plan PCA**")
    st.plotly_chart(pca_scatter(rfm["Segment"], SEG_COLORS, present))

    st.markdown("**Action marketing recommandée**")
    st.dataframe(pd.DataFrame({"Segment": present, "Action": [ACTIONS[s] for s in present]}), hide_index=True)

    st.markdown("**Liste des clients d'un segment**")
    seg = st.selectbox("Segment", present)
    sub = rfm[rfm["Segment"] == seg].sort_values("Monetary", ascending=False)[["CustomerID", "Recency", "Frequency", "Monetary"]]
    st.dataframe(sub.head(50), hide_index=True)
    st.download_button(f"Télécharger les {fr(len(sub))} clients ({seg})", sub.to_csv(index=False).encode("utf-8"),
                       file_name=f"clients_{seg.lower()}.csv", mime="text/csv")

# ================================================================ 5. DEMO
else:
    st.title("Démo : dans quel segment est ce client ?")
    st.caption("Saisissez les trois indicateurs RFM d'un client. Date de référence du modèle : 10 décembre 2011.")

    with st.form("demo"):
        c = st.columns(3)
        R = c[0].number_input("Récence (jours depuis le dernier achat)", min_value=1, max_value=400, value=30)
        F = c[1].number_input("Fréquence (nombre de factures)", min_value=1, max_value=250, value=3)
        M = c[2].number_input("Montant total dépensé (£)", min_value=1.0, max_value=300000.0, value=800.0, step=50.0)
        go_btn = st.form_submit_button("Trouver le segment", type="primary")

    if go_btn:
        try:
            b = load_model()
            km, scaler, remap, noms = b["kmeans"], b["scaler"], b["remap"], b["noms"]
            x = pd.DataFrame([[R, F, M]], columns=["Recency", "Frequency", "Monetary"])
            xs = scaler.transform(np.log1p(x))          # même transformation que l'entraînement
            seg = noms[int(remap[int(km.predict(xs)[0])])]
        except Exception as e:
            st.error(f"Impossible d'appliquer le modèle : {e}")
            st.stop()

        st.success(f"Segment : **{seg}**")
        st.write(ACTIONS.get(seg, ""))
        med = rfm[rfm["Segment"] == seg][["Recency", "Frequency", "Monetary"]].median()
        st.dataframe(pd.DataFrame({
            "Indicateur": ["Récence (jours)", "Fréquence (factures)", "Montant (£)"],
            "Ce client": [R, F, M],
            f"Médiane du segment {seg}": med.round(0).to_numpy(),
        }), hide_index=True)

    with st.expander("Conditions d'utilisation du modèle"):
        st.markdown(
            "- Le RFM doit être **recalculé régulièrement** (la récence dépend de la date de référence).\n"
            "- Le modèle doit être **ré-entraîné périodiquement** : les comportements d'achat évoluent.\n"
            "- Les nouvelles données doivent subir la **même transformation** : `log1p`, puis standardisation avec le même `scaler`.\n"
            "- Les segments découpent un continuum de comportements : ils servent à orienter l'action marketing, pas à classer chaque client de façon stricte.\n"
            "- Les clients sans identifiant ne peuvent pas être segmentés."
        )