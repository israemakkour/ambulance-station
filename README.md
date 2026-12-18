# Placement de stations d'ambulances — Al Hoceïma (Contexte catastrophe)

Application Python + Streamlit d'optimisation combinatoire pour le placement de stations d'ambulances sur la zone d'**Al Hoceïma**, adaptée à la préparation aux catastrophes naturelles (relief rifain, aléa sismique, exposition côtière et coûts de fortification).

## Fonctionnalités principales

- **Jeu de données statique & reproductible (`data/al_hoceima/`)** : quartiers/secteurs d'Al Hoceïma (`neighborhoods.csv`), sites candidats (`candidates.csv`) et matrices précalculées (`travel_time_normal.csv`, `travel_time_disaster.csv`) afin d'éviter des appels API externes pendant l'exécution.
- **Formulation Set Covering sans paramètre de temps** : couverture basée sur la portée spatiale (rayon nominal ajusté selon l'échelle et les contraintes de terrain/risque) et la pondération des quartiers exposés.
- **Trois approches comparées** :
  1. **Glouton + suppression des redondances** (heuristique constructive rapide)
  2. **Recherche tabou** (métaheuristique avec liste taboue et critère d'aspiration)
  3. **Branch and Bound** (méthode exacte protégée par des garde-fous de temps et de nœuds)
- **Interface Streamlit (`App.py`)** :
  - Paramètres adaptés à l'échelle d'Al Hoceïma (facteur d'échelle spatiale, rayon de couverture nominal, régénération des données).
  - Cartes géographiques comparatives (quartiers colorés par risque composite, zones non couvertes, sites candidats et stations retenues).
  - Onglets **Comparaison** et **Étapes détaillées** (dont la courbe de convergence de la recherche tabou).
  - Thème visuel inspiré de la baie d'Al Hoceïma et du Rif.

## Structure du dépôt

```text
ambulance-station/
├── App.py
├── couverture_tabou.py
├── data/
│   └── al_hoceima/
│       ├── generate_al_hoceima_data.py
│       ├── neighborhoods.csv
│       ├── candidates.csv
│       ├── travel_time_normal.csv
│       └── travel_time_disaster.csv
└── README.md
