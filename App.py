"""
Interface du mini-projet : placement de stations d'ambulances à Al Hoceïma
(préparation aux catastrophes : aléa sismique, littoral et relief).
Lancement :  python -m streamlit run App.py
"""

import time
import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from couverture_tabou import (
    glouton,
    supprimer_redondances,
    recherche_tabou,
    branch_and_bound,
    evaluer,
    dessiner,
)
from data.al_hoceima.generate_data import (
    DATA_DIR,
    build_instance_al_hoceima,
    generate_al_hoceima_files,
)

st.set_page_config(page_title="Stations d'ambulances — Al Hoceïma", layout="wide")

# ---------------- Palette Al Hoceïma (Baie méditerranéenne & Rif) ----------------
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F3F8FB 0%, #EEF5F8 45%, #F8FAFC 100%);
            color: #0F2942;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B2545 0%, #134074 100%);
        }
        section[data-testid="stSidebar"] * {
            color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background-color: #00A8E8;
            color: #FFFFFF !important;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #007EA7;
        }
        .hoceima-hero {
            background: linear-gradient(120deg, #0B2545 0%, #0077B6 58%, #00B4D8 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            color: #FFFFFF;
            box-shadow: 0 10px 24px rgba(11, 37, 69, 0.14);
            margin-bottom: 1rem;
            border-left: 6px solid #F4A261;
        }
        .hoceima-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            color: #FFFFFF;
        }
        .hoceima-hero p {
            margin: 0;
            font-size: 0.96rem;
            color: #E0F2FE;
        }
        .hoceima-pill {
            display: inline-block;
            margin-top: 0.65rem;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            background: rgba(244, 162, 97, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.35);
            color: #FFE8D6;
            font-size: 0.8rem;
            font-weight: 600;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #D6E6F2;
            border-top: 4px solid #0077B6;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 4px 12px rgba(15, 41, 66, 0.05);
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
            border-radius: 8px 8px 0 0;
        }
        div[data-testid="stDataFrame"] {
            background: #FFFFFF;
            border-radius: 12px;
            padding: 0.25rem;
            border: 1px solid #D6E6F2;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- Paramètres (barre latérale) ----------------
with st.sidebar:
    st.header("Paramètres · Al Hoceïma")
    echelle_zone = st.slider(
        "Facteur d'échelle spatiale",
        0.8,
        2.5,
        1.2,
        step=0.1,
        help="Adapte l'étendue géographique prise en compte autour d'Al Hoceïma.",
    )
    rayon_couverture = st.slider(
        "Rayon de couverture nominal (km)",
        1.5,
        6.0,
        3.2,
        step=0.2,
        help="Portée nominale d'une station avant réduction liée aux contraintes de terrain/risque.",
    )
    if st.button("Régénérer les données"):
        generate_al_hoceima_files(output_dir=DATA_DIR)
        st.success("Données enregistrées dans data/al_hoceima/")

    st.header("Recherche tabou")
    iterations = st.slider("Itérations", 20, 500, 200, step=20)
    duree_tabou = st.slider("Durée tabou", 1, 20, 8)

    st.header("Branch and Bound")
    calculer_bb = st.checkbox("Calculer l'optimum (Branch and Bound)", value=True)
    limite_bb_s = st.slider("Temps max B&B (s)", 1, 20, 5)
    lancer = st.button("Lancer l'optimisation", type="primary")


st.markdown(
    """
    <div class="hoceima-hero">
        <h1>Placement des stations d'ambulances — Al Hoceïma</h1>
        <p>Optimisation en contexte de catastrophe : relief rifain, aléa sismique, risque côtier et coûts de fortification.</p>
        <span class="hoceima-pill">Baie d'Al Hoceïma · Mode Catastrophe</span>
    </div>
    """,
    unsafe_allow_html=True,
)



def executer_solveurs(instance):
    res = {"inst": instance}
    t0 = time.time()
    res["glouton"] = glouton(instance)
    res["t_glouton"] = time.time() - t0
    res["nettoye"] = supprimer_redondances(res["glouton"], instance)

    t0 = time.time()
    res["tabou"], res["historique"] = recherche_tabou(
        instance, res["nettoye"], iterations=iterations, duree_tabou=duree_tabou
    )
    res["t_tabou"] = time.time() - t0

    if calculer_bb:
        t0 = time.time()
        res["bb"], res["noeuds"] = branch_and_bound(
            instance, res["tabou"], max_temps_s=float(limite_bb_s)
        )
        res["t_bb"] = time.time() - t0

    return res


if lancer:
    inst_active = build_instance_al_hoceima(
        mode="disaster",
        rayon_couverture_km=rayon_couverture,
        echelle_zone=echelle_zone,
    )
    st.session_state["resultats"] = executer_solveurs(inst_active)

if "resultats" not in st.session_state:
    st.info("Réglez les paramètres à gauche puis cliquez sur **Lancer l'optimisation**.")
    st.stop()

r = st.session_state["resultats"]
inst = r["inst"]
cout = lambda sol: evaluer(sol, inst)[0]



def afficher_figure(fig, largeur_px: int = 420):
    """Affiche une figure matplotlib en PNG base64 fiable dans Streamlit."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" '
        f'style="width:100%; max-width:{largeur_px}px; border-radius:12px; '
        f'border:1px solid #D6E6F2; box-shadow:0 6px 16px rgba(11,37,69,0.08);" />',
        unsafe_allow_html=True,
    )


def carte_al_hoceima(solution, titre):
    """Carte géographique d'Al Hoceïma (coordonnées lat/lon, risque et couverture)."""
    df_q = inst["df_quartiers"]
    df_s = inst["df_sites"]
    couverts = set()
    for j in solution:
        couverts |= inst["couverture"][j]

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#EAF4FA")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#90B4C8", alpha=0.55, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#0B2545")
        spine.set_linewidth(0.8)

    lats_q = df_q["lat"].to_numpy(dtype=float)
    lons_q = df_q["lon"].to_numpy(dtype=float)
    risques = df_q["composite_risk"].to_numpy(dtype=float)

    sc = ax.scatter(
        lons_q, lats_q, c=risques, cmap="YlOrRd", vmin=0.2, vmax=0.9,
        s=55, edgecolors="black", linewidths=0.6, zorder=2, label="Quartiers (risque)"
    )
    non_couv_idx = [i for i in range(len(df_q)) if i not in couverts]
    if non_couv_idx:
        ax.scatter(
            lons_q[non_couv_idx], lats_q[non_couv_idx],
            facecolors="none", edgecolors="red", s=130, linewidths=1.8, zorder=3, label="Non couvert"
        )

    non_sel = [j for j in range(len(df_s)) if j not in solution]
    if non_sel:
        ax.scatter(
            df_s.iloc[non_sel]["lon"], df_s.iloc[non_sel]["lat"],
            marker="^", c="slategray", alpha=0.55, s=45, zorder=2, label="Candidat"
        )

    deg_rayon = float(inst["rayon"]) * 0.009
    for j in solution:
        s_row = df_s.iloc[j]
        ax.add_patch(
            plt.Circle((float(s_row["lon"]), float(s_row["lat"])), deg_rayon, color="royalblue", alpha=0.10, zorder=1)
        )
        ax.scatter(
            float(s_row["lon"]), float(s_row["lat"]),
            marker="*", c="#10b981", edgecolors="black", s=200, zorder=4
        )

    for _, q_row in df_q.iterrows():
        ax.annotate(
            str(q_row["name"]).split(" (")[0],
            (float(q_row["lon"]), float(q_row["lat"])),
            textcoords="offset points", xytext=(0, 5), fontsize=6.5, ha="center"
        )

    plt.colorbar(sc, ax=ax, shrink=0.78, label="Risque composite")
    ax.set_xlabel("Longitude (°O)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"{titre}\n{len(solution)} stations | score = {cout(solution):.2f}")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    afficher_figure(fig, largeur_px=430)



# ---------------- Résumé ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Glouton", f"{cout(r['glouton']):.2f}", f"{len(r['glouton'])} stations", delta_color="off")
gain = (
    (cout(r["glouton"]) - cout(r["tabou"])) / cout(r["glouton"]) * 100
    if cout(r["glouton"])
    else 0.0
)
c2.metric("Recherche tabou", f"{cout(r['tabou']):.2f}", f"-{gain:.1f} % vs glouton", delta_color="inverse")
if "bb" in r and cout(r["bb"]):
    ecart = (cout(r["tabou"]) - cout(r["bb"])) / cout(r["bb"]) * 100
    c3.metric(
        "Optimum (Branch and Bound)",
        f"{cout(r['bb']):.2f}",
        f"tabou à {ecart:.1f} %",
        delta_color="off",
    )
else:
    c3.metric("Optimum", "non calculé")

onglet1, onglet2 = st.tabs(["Comparaison", "Étapes détaillées"])

with onglet1:
    colonnes = st.columns(3 if "bb" in r else 2)
    with colonnes[0]:
        carte_al_hoceima(r["glouton"], "Glouton")
    with colonnes[1]:
        carte_al_hoceima(r["tabou"], "Recherche tabou")
    if "bb" in r:
        with colonnes[2]:
            carte_al_hoceima(r["bb"], "Optimum (B&B)")

    lignes = [
        {"Méthode": "Glouton", "Stations": len(r["glouton"]), "Coût": round(cout(r["glouton"]), 2)},
        {"Méthode": "Glouton + nettoyage", "Stations": len(r["nettoye"]), "Coût": round(cout(r["nettoye"]), 2)},
        {"Méthode": "Recherche tabou", "Stations": len(r["tabou"]), "Coût": round(cout(r["tabou"]), 2)},
    ]
    if "bb" in r:
        lignes.append({"Méthode": "Branch and Bound", "Stations": len(r["bb"]), "Coût": round(cout(r["bb"]), 2)})
    st.dataframe(lignes, hide_index=True)

with onglet2:
    st.subheader("Étape 1 · Glouton")
    a, b = st.columns([1, 1])
    with a:
        carte_al_hoceima(r["glouton"], "Glouton")
    with b:
        st.write(f"**{len(r['glouton'])} stations ouvertes**, coût **{cout(r['glouton']):.2f}**.")

    st.subheader("Étape 2 · Nettoyage")
    fermees = r["glouton"] - r["nettoye"]
    if fermees:
        st.write(
            f"Stations fermées : **{', '.join('site ' + str(j) for j in sorted(fermees))}**. "
            f"Coût : {cout(r['glouton']):.2f} → **{cout(r['nettoye']):.2f}**."
        )
    else:
        st.write("Aucune station inutile.")

    st.subheader("Étape 3 · Recherche tabou")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(r["historique"], label="Meilleure solution tabou")
    ax.axhline(cout(r["nettoye"]), color="orange", ls="--", label="Glouton + nettoyage")
    if "bb" in r:
        ax.axhline(cout(r["bb"]), color="green", ls=":", label="Optimum")
    ax.set_xlabel("Itération")
    ax.set_ylabel("Coût")
    ax.legend()
    fig.tight_layout()
    afficher_figure(fig, largeur_px=750)

    if "bb" in r:
        st.subheader("Étape 4 · Branch and Bound")
        cout_bb = max(1e-9, cout(r["bb"]))
        st.write(
            f"Nœuds explorés : **{r['noeuds']}**. "
            f"Optimum : **{cout(r['bb']):.2f}** (écart Tabou : {(cout(r['tabou']) - cout(r['bb'])) / cout_bb * 100:.1f} %)."
        )
