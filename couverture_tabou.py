"""
Mini-projet : Optimisation combinatoire et métaheuristiques
Problème : placement de stations d'ambulances (Set Covering Problem)

Méthodes comparées :
  1. Glouton (heuristique constructive) + suppression des redondances
  2. Recherche tabou (métaheuristique), qui part de la solution gloutonne
  3. Branch and Bound (méthode exacte avec garde-fou), pour connaître l'optimum
"""

import math
import random
import time
import matplotlib.pyplot as plt

PENALITE = 100  # coût ajouté pour chaque quartier NON couvert


# ---------------------------------------------------------------
# 1. DONNÉES : génération d'une ville (synthétique ou mise à l'échelle)
# ---------------------------------------------------------------
def generer_instance(nb_quartiers=100, nb_sites=50, taille_ville=20.0,
                     rayon_couverture=3.5, graine=2):
    """Crée des quartiers, des sites candidats et calcule la couverture sans paramètre de temps."""
    rng = random.Random(graine)
    echelle = float(taille_ville) / 20.0
    rayon = float(rayon_couverture) * echelle

    quartiers = [(rng.uniform(0, taille_ville), rng.uniform(0, taille_ville))
                 for _ in range(nb_quartiers)]
    sites = [(rng.uniform(0, taille_ville), rng.uniform(0, taille_ville))
             for _ in range(nb_sites)]

    for q in quartiers:
        if all(math.dist(q, s) > rayon for s in sites):
            sites.append((
                min(float(taille_ville), max(0.0, q[0] + rng.uniform(-0.8 * echelle, 0.8 * echelle))),
                min(float(taille_ville), max(0.0, q[1] + rng.uniform(-0.8 * echelle, 0.8 * echelle))),
            ))

    couts = [rng.randint(5, 15) for _ in sites]
    couverture = [
        {i for i, q in enumerate(quartiers) if math.dist(q, s) <= rayon}
        for s in sites
    ]

    return {
        "quartiers": quartiers,
        "sites": sites,
        "couts": couts,
        "couverture": couverture,
        "rayon": rayon,
        "taille_ville": float(taille_ville),
        "est_reel": False,
    }


# ---------------------------------------------------------------
# 2. ÉVALUATION d'une solution
# ---------------------------------------------------------------
def quartiers_couverts(solution, inst):
    couverts = set()
    for j in solution:
        couverts |= inst["couverture"][j]
    return couverts


def _poids_quartiers(inst):
    if "risques" in inst and "poids_pop" in inst and inst.get("mode") == "disaster":
        return [
            float(p) * (1.0 + 0.65 * float(r))
            for p, r in zip(inst["poids_pop"], inst["risques"])
        ]
    if "poids_pop" in inst:
        return [float(p) for p in inst["poids_pop"]]
    return [1.0] * len(inst["quartiers"])


def evaluer(solution, inst):
    """Fonction objectif = coût total + pénalité pour les quartiers non couverts."""
    cout = sum(inst["couts"][j] for j in solution)
    couverts = quartiers_couverts(solution, inst)
    poids = _poids_quartiers(inst)
    manquants = sum(
        poids[i] for i in range(len(inst["quartiers"])) if i not in couverts
    )
    nb_non_couverts = len(inst["quartiers"]) - len(couverts)
    return cout + PENALITE * manquants, nb_non_couverts


# ---------------------------------------------------------------
# 3. GLOUTON
# ---------------------------------------------------------------
def glouton(inst):
    """À chaque étape, ouvrir le site qui couvre le plus de quartiers
    non couverts (pondérés si applicable) PAR DIRHAM dépensé."""
    poids = _poids_quartiers(inst)
    non_couverts = set(range(len(inst["quartiers"])))
    solution = set()
    while non_couverts:
        meilleur_site, meilleur_ratio = None, 0.0
        for j in range(len(inst["sites"])):
            if j in solution:
                continue
            gain = sum(poids[i] for i in (inst["couverture"][j] & non_couverts))
            ratio = gain / inst["couts"][j]
            if ratio > meilleur_ratio:
                meilleur_site, meilleur_ratio = j, ratio
        if meilleur_site is None:
            break
        solution.add(meilleur_site)
        non_couverts -= inst["couverture"][meilleur_site]
    return solution


def supprimer_redondances(solution, inst):
    """Ferme les stations devenues inutiles (on essaie d'abord les plus chères)."""
    solution = set(solution)
    for j in sorted(solution, key=lambda j: -inst["couts"][j]):
        if len(quartiers_couverts(solution - {j}, inst)) == len(inst["quartiers"]):
            solution.remove(j)
    return solution


# ---------------------------------------------------------------
# 4. RECHERCHE TABOU
# ---------------------------------------------------------------
def mouvements(solution, nb_sites):
    simples = [(j,) for j in range(nb_sites)]
    echanges = [(a, b) for a in solution for b in range(nb_sites) if b not in solution]
    return simples + echanges


def recherche_tabou(inst, solution_initiale, iterations=200, duree_tabou=8):
    nb_sites = len(inst["sites"])
    courante = set(solution_initiale)
    meilleure = set(courante)
    f_meilleure, _ = evaluer(meilleure, inst)
    tabou_jusqua = [0] * nb_sites
    historique = []

    for it in range(1, iterations + 1):
        meilleur_mouvement, f_mouvement = None, float("inf")

        for mvt in mouvements(courante, nb_sites):
            voisin = courante ^ set(mvt)
            f_voisin, manquants = evaluer(voisin, inst)
            est_tabou = any(tabou_jusqua[j] > it for j in mvt)
            aspiration = manquants == 0 and f_voisin < f_meilleure
            if (not est_tabou or aspiration) and f_voisin < f_mouvement:
                meilleur_mouvement, f_mouvement = mvt, f_voisin

        if meilleur_mouvement is None:
            break

        courante ^= set(meilleur_mouvement)
        for j in meilleur_mouvement:
            tabou_jusqua[j] = it + duree_tabou

        f_courante, manquants = evaluer(courante, inst)
        if manquants == 0 and f_courante < f_meilleure:
            meilleure, f_meilleure = set(courante), f_courante
        historique.append(f_meilleure)

    return supprimer_redondances(meilleure, inst), historique


# ---------------------------------------------------------------
# 5. BRANCH AND BOUND (méthode exacte avec garde-fou)
# ---------------------------------------------------------------
def branch_and_bound(inst, solution_initiale, max_temps_s=5.0, max_noeuds=250_000):
    couts, couv = inst["couts"], inst["couverture"]
    nb_q, nb_s = len(inst["quartiers"]), len(inst["sites"])
    sites_de = [{j for j in range(nb_s) if i in couv[j]} for i in range(nb_q)]

    if any(len(sites_de[i]) == 0 for i in range(nb_q)):
        return set(solution_initiale), 0

    meilleure = set(solution_initiale)
    meilleur_cout = sum(couts[j] for j in meilleure)
    noeuds = 0
    t_debut = time.time()
    interrompu = False

    def borne_inferieure(non_couverts, interdits):
        utilises, borne = set(), 0
        candidats = []
        for i in non_couverts:
            possibles = sites_de[i] - interdits
            if not possibles:
                return math.inf
            candidats.append((min(couts[j] for j in possibles), possibles))
        for cout_min, possibles in sorted(candidats, key=lambda c: -c[0]):
            if not (possibles & utilises):
                borne += cout_min
                utilises |= possibles
        return borne

    def explorer(solution, cout, non_couverts, interdits):
        nonlocal meilleure, meilleur_cout, noeuds, interrompu
        if interrompu:
            return
        noeuds += 1
        if noeuds >= max_noeuds or (time.time() - t_debut) >= max_temps_s:
            interrompu = True
            return
        if not non_couverts:
            if cout < meilleur_cout:
                meilleure, meilleur_cout = set(solution), cout
            return
        if cout + borne_inferieure(non_couverts, interdits) >= meilleur_cout:
            return

        i = min(non_couverts, key=lambda idx: len(sites_de[idx] - interdits))
        interdits = set(interdits)
        for j in sorted(sites_de[i] - interdits, key=lambda idx: couts[idx]):
            explorer(solution | {j}, cout + couts[j], non_couverts - couv[j], interdits)
            interdits.add(j)

    explorer(set(), 0, set(range(nb_q)), set())
    return meilleure, noeuds


# ---------------------------------------------------------------
# 6. RÉSILIENCE NORMAL VS. CATASTROPHE
# ---------------------------------------------------------------
def evaluer_resilience(solution_normale, inst_normal, inst_catastrophe):
    nb_q = len(inst_catastrophe["quartiers"])
    couverts_cat = quartiers_couverts(solution_normale, inst_catastrophe)
    taux_couv_cat = (len(couverts_cat) / nb_q * 100.0) if nb_q else 100.0
    cout_cat = sum(inst_catastrophe["couts"][j] for j in solution_normale)
    return {
        "stations": len(solution_normale),
        "cout_catastrophe": cout_cat,
        "quartiers_couverts": len(couverts_cat),
        "quartiers_total": nb_q,
        "taux_couverture_pct": round(taux_couv_cat, 1),
        "quartiers_non_couverts": nb_q - len(couverts_cat),
    }


# ---------------------------------------------------------------
# 7. VISUALISATION
# ---------------------------------------------------------------
def dessiner(ax, inst, solution, titre):
    qx, qy = zip(*inst["quartiers"])
    sx, sy = zip(*inst["sites"])
    taille = float(inst.get("taille_ville", 20.0))
    ax.scatter(sx, sy, marker="^", c="lightgray", s=40, label="Site candidat")
    for j in solution:
        x, y = inst["sites"][j]
        ax.add_patch(plt.Circle((x, y), inst["rayon"], color="tab:blue", alpha=0.12))
        ax.scatter(x, y, marker="*", c="red", s=180, zorder=3)
    ax.scatter(qx, qy, c="black", s=12, label="Quartier", zorder=2)
    cout, _ = evaluer(solution, inst)
    ax.set_title(f"{titre}\n{len(solution)} stations, coût = {cout}")
    ax.set_aspect("equal")
    ax.set_xlim(0, taille)
    ax.set_ylim(0, taille)
