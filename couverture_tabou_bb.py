"""
Mini-projet : Optimisation combinatoire et métaheuristiques
Problème : placement de stations d'ambulances (Set Covering Problem)

Objectif : choisir quels sites ouvrir pour que CHAQUE quartier soit
à moins de T minutes d'une station, en minimisant le coût total.

Méthodes comparées :
  1. Glouton (heuristique constructive) + suppression des redondances
  2. Recherche tabou (métaheuristique), qui part de la solution gloutonne
  3. Branch and Bound (méthode exacte), pour connaître l'optimum

Installation : pip install matplotlib
"""

import math
import random
import time
import matplotlib.pyplot as plt

PENALITE = 100  # coût ajouté pour chaque quartier NON couvert


# ---------------------------------------------------------------
# 1. DONNÉES : génération d'une ville fictive
# ---------------------------------------------------------------
def generer_instance(nb_quartiers=100, nb_sites=50, taille_ville=20,
                     vitesse_kmh=40, temps_max_min=6, graine=2):
    """Crée des quartiers, des sites candidats et calcule la couverture."""
    rng = random.Random(graine)

    # Positions (en km) des quartiers et des sites candidats
    quartiers = [(rng.uniform(0, taille_ville), rng.uniform(0, taille_ville))
                 for _ in range(nb_quartiers)]
    sites = [(rng.uniform(0, taille_ville), rng.uniform(0, taille_ville))
             for _ in range(nb_sites)]

    # Distance maximale parcourue en temps_max minutes
    rayon = vitesse_kmh * temps_max_min / 60

    # Si un quartier n'est couvert par aucun site, on ajoute un site près de lui
    for q in quartiers:
        if all(math.dist(q, s) > rayon for s in sites):
            sites.append((q[0] + rng.uniform(-1, 1), q[1] + rng.uniform(-1, 1)))

    # Coût d'ouverture de chaque site (ex. en centaines de milliers de DH)
    couts = [rng.randint(5, 15) for _ in sites]

    # couverture[j] = ensemble des quartiers couverts par le site j
    couverture = [{i for i, q in enumerate(quartiers) if math.dist(q, s) <= rayon}
                  for s in sites]

    return {"quartiers": quartiers, "sites": sites, "couts": couts,
            "couverture": couverture, "rayon": rayon}


# ---------------------------------------------------------------
# 2. ÉVALUATION d'une solution
# ---------------------------------------------------------------
def quartiers_couverts(solution, inst):
    couverts = set()
    for j in solution:
        couverts |= inst["couverture"][j]
    return couverts


def evaluer(solution, inst):
    """Fonction objectif = coût total + pénalité pour les quartiers non couverts."""
    cout = sum(inst["couts"][j] for j in solution)
    manquants = len(inst["quartiers"]) - len(quartiers_couverts(solution, inst))
    return cout + PENALITE * manquants, manquants


# ---------------------------------------------------------------
# 3. GLOUTON
# ---------------------------------------------------------------
def glouton(inst):
    """À chaque étape, ouvrir le site qui couvre le plus de quartiers
    non couverts PAR DIRHAM dépensé."""
    non_couverts = set(range(len(inst["quartiers"])))
    solution = set()
    while non_couverts:
        meilleur_site, meilleur_ratio = None, 0
        for j in range(len(inst["sites"])):
            if j in solution:
                continue
            ratio = len(inst["couverture"][j] & non_couverts) / inst["couts"][j]
            if ratio > meilleur_ratio:
                meilleur_site, meilleur_ratio = j, ratio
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
    """Liste de tous les mouvements possibles depuis une solution :
    - (j,)   : ouvrir le site j s'il est fermé, ou le fermer s'il est ouvert
    - (a, b) : échanger, c'est-à-dire fermer le site ouvert a et ouvrir le site fermé b"""
    simples = [(j,) for j in range(nb_sites)]
    echanges = [(a, b) for a in solution for b in range(nb_sites) if b not in solution]
    return simples + echanges


def recherche_tabou(inst, solution_initiale, iterations=200, duree_tabou=8):
    """
    À chaque itération on teste TOUS les voisins et on prend le MEILLEUR voisin
    non tabou, même s'il est moins bon que la solution actuelle (c'est ce qui
    permet de sortir des minima locaux). Les sites modifiés deviennent tabous
    pendant `duree_tabou` itérations : on n'a pas le droit d'y retoucher, ce qui
    évite de tourner en rond. Exception (critère d'aspiration) : un mouvement
    tabou est autorisé s'il donne une solution meilleure que la meilleure connue.
    """
    nb_sites = len(inst["sites"])
    courante = set(solution_initiale)
    meilleure = set(courante)
    f_meilleure, _ = evaluer(meilleure, inst)
    tabou_jusqua = [0] * nb_sites   # site j interdit jusqu'à l'itération tabou_jusqua[j]
    historique = []

    for it in range(1, iterations + 1):
        meilleur_mouvement, f_mouvement = None, float("inf")

        for mvt in mouvements(courante, nb_sites):
            voisin = courante ^ set(mvt)     # ^ ouvre les sites fermés et ferme les ouverts
            f_voisin, manquants = evaluer(voisin, inst)
            est_tabou = any(tabou_jusqua[j] > it for j in mvt)
            aspiration = manquants == 0 and f_voisin < f_meilleure
            if (not est_tabou or aspiration) and f_voisin < f_mouvement:
                meilleur_mouvement, f_mouvement = mvt, f_voisin

        if meilleur_mouvement is None:      # tous les mouvements sont tabous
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
# 5. BRANCH AND BOUND (méthode exacte)
# ---------------------------------------------------------------
def branch_and_bound(inst, solution_initiale):
    """
    Séparation (branch) : on prend le quartier non couvert le plus difficile
    (celui qui a le moins de sites possibles) et on crée une branche pour
    chaque site qui peut le couvrir. Dans la k-ième branche, les sites des
    branches précédentes sont interdits (sinon on explorerait plusieurs fois
    la même solution).

    Évaluation (bound) : borne inférieure du coût restant. On choisit des
    quartiers non couverts qui n'ont AUCUN site candidat en commun : chacun
    demandera forcément une station différente, donc la somme de leurs coûts
    minimaux est un minimum garanti. Si coût actuel + borne >= meilleure
    solution connue, on coupe la branche.
    """
    couts, couv = inst["couts"], inst["couverture"]
    nb_q, nb_s = len(inst["quartiers"]), len(inst["sites"])
    sites_de = [{j for j in range(nb_s) if i in couv[j]} for i in range(nb_q)]

    meilleure = set(solution_initiale)                 # borne supérieure de départ
    meilleur_cout = sum(couts[j] for j in meilleure)
    noeuds = 0

    def borne_inferieure(non_couverts, interdits):
        utilises, borne = set(), 0
        candidats = []
        for i in non_couverts:
            possibles = sites_de[i] - interdits
            if not possibles:
                return math.inf                        # quartier impossible à couvrir
            candidats.append((min(couts[j] for j in possibles), possibles))
        for cout_min, possibles in sorted(candidats, key=lambda c: -c[0]):
            if not (possibles & utilises):
                borne += cout_min
                utilises |= possibles
        return borne

    def explorer(solution, cout, non_couverts, interdits):
        nonlocal meilleure, meilleur_cout, noeuds
        noeuds += 1
        if not non_couverts:                           # solution complète
            if cout < meilleur_cout:
                meilleure, meilleur_cout = set(solution), cout
            return
        if cout + borne_inferieure(non_couverts, interdits) >= meilleur_cout:
            return                                     # élagage

        i = min(non_couverts, key=lambda i: len(sites_de[i] - interdits))
        interdits = set(interdits)
        for j in sorted(sites_de[i] - interdits, key=lambda j: couts[j]):
            explorer(solution | {j}, cout + couts[j], non_couverts - couv[j], interdits)
            interdits.add(j)

    explorer(set(), 0, set(range(nb_q)), set())
    return meilleure, noeuds


# ---------------------------------------------------------------
# 6. VISUALISATION
# ---------------------------------------------------------------
def dessiner(ax, inst, solution, titre):
    qx, qy = zip(*inst["quartiers"])
    sx, sy = zip(*inst["sites"])
    ax.scatter(sx, sy, marker="^", c="lightgray", s=40, label="Site candidat")
    for j in solution:
        x, y = inst["sites"][j]
        ax.add_patch(plt.Circle((x, y), inst["rayon"], color="tab:blue", alpha=0.12))
        ax.scatter(x, y, marker="*", c="red", s=180, zorder=3)
    ax.scatter(qx, qy, c="black", s=12, label="Quartier", zorder=2)
    cout, _ = evaluer(solution, inst)
    ax.set_title(f"{titre}\n{len(solution)} stations, coût = {cout}")
    ax.set_aspect("equal")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)


# ---------------------------------------------------------------
# 7. PROGRAMME PRINCIPAL : protocole expérimental
# ---------------------------------------------------------------
if __name__ == "__main__":
    inst = generer_instance()
    print(f"{len(inst['quartiers'])} quartiers, {len(inst['sites'])} sites candidats, "
          f"rayon de couverture = {inst['rayon']:.2f} km\n")

    t = time.time()
    sol_g = glouton(inst)
    sol_gn = supprimer_redondances(sol_g, inst)
    t_g = time.time() - t

    t = time.time()
    sol_t, hist_t = recherche_tabou(inst, sol_gn)
    t_t = time.time() - t

    t = time.time()
    sol_bb, noeuds = branch_and_bound(inst, sol_t)   # la solution tabou sert de borne de départ
    t_bb = time.time() - t

    print(f"{'Méthode':<24}{'Stations':>9}{'Coût':>7}{'Temps (s)':>11}")
    print(f"{'Glouton':<24}{len(sol_g):>9}{evaluer(sol_g, inst)[0]:>7}")
    print(f"{'Glouton + nettoyage':<24}{len(sol_gn):>9}{evaluer(sol_gn, inst)[0]:>7}{t_g:>11.4f}")
    print(f"{'Recherche tabou':<24}{len(sol_t):>9}{evaluer(sol_t, inst)[0]:>7}{t_t:>11.4f}")
    print(f"{'Branch and Bound':<24}{len(sol_bb):>9}{evaluer(sol_bb, inst)[0]:>7}{t_bb:>11.4f}"
          f"   ({noeuds} nœuds explorés)")

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    dessiner(axes[0], inst, sol_g, "Glouton")
    dessiner(axes[1], inst, sol_t, "Recherche tabou")
    dessiner(axes[2], inst, sol_bb, "Branch and Bound (optimum)")
    axes[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig("carte_solutions.png", dpi=110)

    plt.figure(figsize=(7, 4))
    plt.plot(hist_t, label="Recherche tabou (meilleure solution)")
    plt.axhline(evaluer(sol_gn, inst)[0], color="orange", ls="--", label="Glouton + nettoyage")
    plt.axhline(evaluer(sol_bb, inst)[0], color="green", ls=":", label="Optimum (B&B)")
    plt.xlabel("Itération")
    plt.ylabel("Coût")
    plt.title("Convergence de la recherche tabou")
    plt.legend()
    plt.tight_layout()
    plt.savefig("convergence.png", dpi=120)
    plt.show()