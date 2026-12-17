"""
Interface du mini-projet : placement de stations d'ambulances.
Lancement :  streamlit run app.py   (s'ouvre dans le navigateur)
Ce fichier doit être dans le même dossier que couverture_tabou_bb.py
"""

import time
import matplotlib.pyplot as plt
import streamlit as st

from couverture_tabou_bb import (generer_instance, glouton, supprimer_redondances,
                                 recherche_tabou, branch_and_bound, evaluer, dessiner)

st.set_page_config(page_title="Stations d'ambulances", layout="wide")

st.title("Où placer les stations d'ambulances ?")
st.write("Chaque quartier doit être à moins de **T minutes** d'une station. "
         "On cherche les sites à ouvrir pour couvrir toute la ville **au coût minimal**.")

# ---------------- Paramètres (barre latérale) ----------------
with st.sidebar:
    st.header("La ville")
    nb_quartiers = st.slider("Nombre de quartiers", 20, 200, 100, step=10)
    nb_sites = st.slider("Sites candidats", 10, 80, 50, step=5)
    temps_max = st.slider("Temps maximum (min)", 3, 12, 6)
    vitesse = st.slider("Vitesse de l'ambulance (km/h)", 20, 80, 40, step=5)
    graine = st.number_input("Graine (change la ville)", 0, 999, 2)

    st.header("Recherche tabou")
    iterations = st.slider("Itérations", 20, 500, 200, step=20)
    duree_tabou = st.slider("Durée tabou", 1, 20, 8)

    calculer_bb = st.checkbox("Calculer l'optimum (Branch and Bound)", value=True,
                              help="Méthode exacte : peut devenir lente pour les grandes villes.")
    lancer = st.button("Lancer l'optimisation", type="primary")

# ---------------- Calcul ----------------
if lancer:
    inst = generer_instance(nb_quartiers, nb_sites, 20, vitesse, temps_max, graine)
    r = {"inst": inst}

    t = time.time()
    r["glouton"] = glouton(inst)
    r["t_glouton"] = time.time() - t
    r["nettoye"] = supprimer_redondances(r["glouton"], inst)

    t = time.time()
    r["tabou"], r["historique"] = recherche_tabou(inst, r["nettoye"], iterations, duree_tabou)
    r["t_tabou"] = time.time() - t

    if calculer_bb:
        t = time.time()
        r["bb"], r["noeuds"] = branch_and_bound(inst, r["tabou"])
        r["t_bb"] = time.time() - t

    st.session_state["resultats"] = r

if "resultats" not in st.session_state:
    st.info("Réglez les paramètres à gauche, puis cliquez sur **Lancer l'optimisation**.")
    st.stop()

r = st.session_state["resultats"]
inst = r["inst"]
cout = lambda sol: evaluer(sol, inst)[0]


def carte(solution, titre):
    fig, ax = plt.subplots(figsize=(5, 5))
    dessiner(ax, inst, solution, titre)
    st.pyplot(fig)
    plt.close(fig)


# ---------------- Résumé ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Glouton", f"{cout(r['glouton'])}", f"{len(r['glouton'])} stations", delta_color="off")
gain = (cout(r["glouton"]) - cout(r["tabou"])) / cout(r["glouton"]) * 100
c2.metric("Recherche tabou", f"{cout(r['tabou'])}", f"-{gain:.1f} % vs glouton", delta_color="inverse")
if "bb" in r:
    ecart = (cout(r["tabou"]) - cout(r["bb"])) / cout(r["bb"]) * 100
    c3.metric("Optimum (Branch and Bound)", f"{cout(r['bb'])}", f"tabou à {ecart:.1f} %",
              delta_color="off")
else:
    c3.metric("Optimum", "non calculé")

onglet1, onglet2 = st.tabs(["Comparaison", "Étapes détaillées"])

# ---------------- Onglet 1 : comparaison ----------------
with onglet1:
    colonnes = st.columns(3 if "bb" in r else 2)
    with colonnes[0]:
        carte(r["glouton"], "Glouton")
    with colonnes[1]:
        carte(r["tabou"], "Recherche tabou")
    if "bb" in r:
        with colonnes[2]:
            carte(r["bb"], "Optimum (B&B)")

    lignes = [
        {"Méthode": "Glouton", "Stations": len(r["glouton"]), "Coût": cout(r["glouton"]),
         "Temps (s)": round(r["t_glouton"], 4)},
        {"Méthode": "Glouton + nettoyage", "Stations": len(r["nettoye"]), "Coût": cout(r["nettoye"]),
         "Temps (s)": None},
        {"Méthode": "Recherche tabou", "Stations": len(r["tabou"]), "Coût": cout(r["tabou"]),
         "Temps (s)": round(r["t_tabou"], 4)},
    ]
    if "bb" in r:
        lignes.append({"Méthode": "Branch and Bound", "Stations": len(r["bb"]),
                       "Coût": cout(r["bb"]), "Temps (s)": round(r["t_bb"], 4)})
    st.dataframe(lignes, hide_index=True)

# ---------------- Onglet 2 : étapes ----------------
with onglet2:
    st.subheader("Étape 1 · Glouton")
    st.write("À chaque tour, on ouvre le site qui couvre le plus de quartiers encore "
             "non couverts **par dirham dépensé**, jusqu'à ce que tout soit couvert.")
    a, b = st.columns([1, 1])
    with a:
        carte(r["glouton"], "Glouton")
    with b:
        st.write(f"**{len(r['glouton'])} stations ouvertes**, coût **{cout(r['glouton'])}**.")
        st.write("Limite : le glouton ne revient jamais sur un choix, même quand une "
                 "station ouverte au début devient inutile.")

    st.subheader("Étape 2 · Nettoyage")
    fermees = r["glouton"] - r["nettoye"]
    if fermees:
        st.write(f"Stations inutiles fermées : **{', '.join('site ' + str(j) for j in sorted(fermees))}**. "
                 f"Coût : {cout(r['glouton'])} → **{cout(r['nettoye'])}**.")
    else:
        st.write("Aucune station inutile : le nettoyage ne change rien ici.")

    st.subheader("Étape 3 · Recherche tabou")
    st.write("On part de la solution nettoyée. À chaque itération on teste tous les voisins "
             "(ouvrir, fermer ou échanger un site), on garde le meilleur même s'il est moins bon, "
             f"et les sites modifiés deviennent **tabous** pendant {duree_tabou} itérations.")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(r["historique"], label="Meilleure solution tabou")
    ax.axhline(cout(r["nettoye"]), color="orange", ls="--", label="Glouton + nettoyage")
    if "bb" in r:
        ax.axhline(cout(r["bb"]), color="green", ls=":", label="Optimum")
    ax.set_xlabel("Itération")
    ax.set_ylabel("Coût")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    if "bb" in r:
        st.subheader("Étape 4 · Branch and Bound")
        st.write(f"La méthode exacte a exploré **{r['noeuds']} nœuds** en {r['t_bb']:.3f} s. "
                 "Elle coupe toute branche dont le coût minimum garanti dépasse déjà la "
                 "meilleure solution connue. Résultat : l'optimum vaut "
                 f"**{cout(r['bb'])}**, la recherche tabou est donc à "
                 f"{(cout(r['tabou']) - cout(r['bb'])) / cout(r['bb']) * 100:.1f} % de l'optimum.")