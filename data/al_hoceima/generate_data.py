"""
Génération et chargement reproductible des données géographiques et des matrices
de couverture / distance pour Al Hoceïma (scénarios Normal et Catastrophe).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance orthodromique en kilomètres entre deux points (lat, lon)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _base_neighborhoods() -> list[dict]:
    """Quartiers et secteurs d'Al Hoceïma avec coordonnées et attributs de risque."""
    return [
        ("Centre Ville", 35.2446, -3.9372, 1.35, 0.65, 0.35, 0.35, 1.22),
        ("Mirador / Mirador Haut", 35.2498, -3.9325, 1.25, 0.88, 0.55, 0.85, 1.38),
        ("Aghza Abulay", 35.2472, -3.9418, 1.20, 0.90, 0.45, 0.82, 1.36),
        ("Morro Viejo", 35.2485, -3.9282, 0.95, 0.78, 0.72, 0.75, 1.34),
        ("Barrio Briro", 35.2422, -3.9405, 1.15, 0.72, 0.25, 0.50, 1.25),
        ("Barrio Heddu", 35.2405, -3.9355, 1.10, 0.68, 0.20, 0.45, 1.24),
        ("Hay El Manzeh", 35.2378, -3.9315, 1.20, 0.62, 0.15, 0.40, 1.22),
        ("Marmuca", 35.2355, -3.9390, 1.05, 0.66, 0.15, 0.52, 1.26),
        ("Souani", 35.2330, -3.9255, 1.30, 0.64, 0.48, 0.30, 1.20),
        ("Plage Quemado", 35.2452, -3.9248, 0.85, 0.74, 0.88, 0.68, 1.32),
        ("Cala Bonita", 35.2385, -3.9185, 0.75, 0.70, 0.84, 0.62, 1.30),
        ("Sfiha", 35.2285, -3.9140, 1.00, 0.72, 0.82, 0.35, 1.24),
        ("Port d'Al Hoceïma", 35.2525, -3.9355, 0.80, 0.76, 0.90, 0.45, 1.28),
        ("Sabadiya / Corniche Est", 35.2420, -3.9215, 0.85, 0.70, 0.78, 0.58, 1.28),
        ("Ajdir (Périphérie Sud-Est)", 35.2145, -3.9025, 1.15, 0.75, 0.52, 0.32, 1.22),
        ("Rouadi (Côte Ouest)", 35.2410, -3.9565, 0.70, 0.78, 0.74, 0.78, 1.38),
        ("Aït Moussa Ou Amar", 35.2260, -3.9485, 0.85, 0.74, 0.20, 0.68, 1.35),
        ("Izemmouren / Nord-Ouest", 35.2335, -3.9530, 0.80, 0.76, 0.30, 0.72, 1.36),
    ]


def _base_candidates() -> list[dict]:
    """Sites candidats pour stations d'ambulances à Al Hoceïma."""
    return [
        ("Site 0 · Centre / Place Mohammed VI", 35.2442, -3.9360, 11, 4, 55, 0.92),
        ("Site 1 · Plateau Mirador Sud", 35.2458, -3.9310, 10, 5, 85, 0.84),
        ("Site 2 · Hay El Manzeh / Axe Sud", 35.2385, -3.9325, 9, 3, 62, 0.90),
        ("Site 3 · Souani / Entrée Sud-Est", 35.2320, -3.9240, 9, 4, 38, 0.88),
        ("Site 4 · Barrio Briro / Ouest", 35.2415, -3.9420, 10, 4, 68, 0.82),
        ("Site 5 · Marmuca / Hauteurs Ouest", 35.2345, -3.9405, 11, 5, 95, 0.76),
        ("Site 6 · Sfiha / Littoral Est", 35.2295, -3.9165, 10, 6, 22, 0.74),
        ("Site 7 · Zone Portuaire / Accès Haut", 35.2490, -3.9365, 12, 6, 48, 0.78),
        ("Site 8 · Ajdir / Pôle Est", 35.2165, -3.9055, 9, 4, 28, 0.86),
        ("Site 9 · Izemmouren / Versant Ouest", 35.2315, -3.9505, 10, 5, 110, 0.72),
        ("Site 10 · Côté Sud / Rocade", 35.2255, -3.9320, 8, 3, 75, 0.85),
        ("Site 11 · Corniche / Hauteurs Quemado", 35.2435, -3.9265, 11, 5, 72, 0.79),
    ]


def generate_al_hoceima_files(
    output_dir: Path = DATA_DIR,
    graine: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Génère et enregistre les fichiers CSV statiques d'Al Hoceïma."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(graine)

    n_rows = []
    for idx, (nom, lat, lon, pop_w, seis, coast, slope, sinu) in enumerate(_base_neighborhoods()):
        comp = round(float(0.45 * seis + 0.25 * coast + 0.30 * slope), 3)
        n_rows.append({
            "id": idx,
            "name": nom,
            "lat": lat,
            "lon": lon,
            "population_weight": pop_w,
            "seismic_risk": seis,
            "coastal_risk": coast,
            "slope_risk": slope,
            "composite_risk": comp,
            "road_sinuosity": sinu,
        })
    df_q = pd.DataFrame(n_rows)

    c_rows = []
    for idx, (nom, lat, lon, b_cost, f_cost, elev, acc) in enumerate(_base_candidates()):
        c_rows.append({
            "id": idx,
            "name": nom,
            "lat": lat,
            "lon": lon,
            "base_cost": b_cost,
            "fortification_cost": f_cost,
            "disaster_cost": b_cost + f_cost,
            "elevation_m": elev,
            "access_score": acc,
        })
    df_s = pd.DataFrame(c_rows)

    n_q, n_s = len(df_q), len(df_s)
    mat_norm = np.zeros((n_s, n_q), dtype=float)
    mat_dis = np.zeros((n_s, n_q), dtype=float)
    perturbation = rng.uniform(1.08, 1.40, size=(n_s, n_q))

    for j, s in df_s.iterrows():
        for i, q in df_q.iterrows():
            dist_km = haversine_km(s["lat"], s["lon"], q["lat"], q["lon"])
            eff_norm = dist_km * float(q["road_sinuosity"]) / max(0.5, float(s["access_score"]))
            facteur_risque = (
                1.0
                + 0.65 * float(q["composite_risk"])
                + 0.30 * max(0.0, 1.0 - float(s["access_score"]))
            )
            eff_dis = eff_norm * facteur_risque * float(perturbation[j, i])
            if float(q["composite_risk"]) > 0.75 and dist_km > 2.2 and ((j + i) % 4 == 0):
                eff_dis *= 1.65

            mat_norm[j, i] = round(eff_norm, 3)
            mat_dis[j, i] = round(eff_dis, 3)

    q_cols = [f"q_{i}" for i in range(n_q)]
    df_t_norm = pd.DataFrame(mat_norm, columns=q_cols)
    df_t_dis = pd.DataFrame(mat_dis, columns=q_cols)

    df_q.to_csv(output_dir / "neighborhoods.csv", index=False)
    df_s.to_csv(output_dir / "candidates.csv", index=False)
    df_t_norm.to_csv(output_dir / "travel_time_normal.csv", index=False)
    df_t_dis.to_csv(output_dir / "travel_time_disaster.csv", index=False)

    return df_q, df_s, df_t_norm, df_t_dis


def load_al_hoceima_datasets(
    output_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Charge les fichiers statiques d'Al Hoceïma, ou les génère s'ils n'existent pas encore."""
    p_q = output_dir / "neighborhoods.csv"
    p_s = output_dir / "candidates.csv"
    p_tn = output_dir / "travel_time_normal.csv"
    p_td = output_dir / "travel_time_disaster.csv"

    if not (p_q.exists() and p_s.exists() and p_tn.exists() and p_td.exists()):
        df_q, df_s, df_tn, df_td = generate_al_hoceima_files(output_dir=output_dir)
        return df_q, df_s, df_tn.to_numpy(dtype=float), df_td.to_numpy(dtype=float)

    df_q = pd.read_csv(p_q)
    df_s = pd.read_csv(p_s)
    mat_norm = pd.read_csv(p_tn).to_numpy(dtype=float)
    mat_dis = pd.read_csv(p_td).to_numpy(dtype=float)
    return df_q, df_s, mat_norm, mat_dis


def build_instance_al_hoceima(
    mode: str = "normal",
    rayon_couverture_km: float = 3.2,
    echelle_zone: float = 1.0,
    output_dir: Path = DATA_DIR,
) -> dict:
    """
    Construit une instance Set Covering pour Al Hoceïma sans paramètre de temps.
    mode : "normal" ou "disaster".
    """
    df_q, df_s, mat_norm, mat_dis = load_al_hoceima_datasets(output_dir=output_dir)
    is_disaster = mode == "disaster"

    # Mise à l'échelle spatiale de la zone étudiée (ex: extension côtière/périphérique)
    mat_norm_eff = mat_norm * float(echelle_zone)
    mat_dis_eff = mat_dis * float(echelle_zone)
    mat_active = mat_dis_eff if is_disaster else mat_norm_eff

    # En mode catastrophe, la portée effective d'une station est réduite par le risque local
    rayon_effectif = float(rayon_couverture_km) * (0.72 if is_disaster else 1.0)

    coords_q = list(zip(df_q["lat"].astype(float), df_q["lon"].astype(float)))
    coords_s = list(zip(df_s["lat"].astype(float), df_s["lon"].astype(float)))

    couts_norm = df_s["base_cost"].astype(int).tolist()
    couts_dis = df_s["disaster_cost"].astype(int).tolist()
    couts = couts_dis if is_disaster else couts_norm

    couverture = [
        {i for i in range(len(df_q)) if mat_active[j, i] <= rayon_effectif}
        for j in range(len(df_s))
    ]

    return {
        "quartiers": coords_q,
        "sites": coords_s,
        "couts": couts,
        "couverture": couverture,
        "rayon": rayon_effectif,
        "echelle_zone": float(echelle_zone),
        "mode": "disaster" if is_disaster else "normal",
        "est_reel": True,
        "ville": "Al Hoceïma",
        "noms_quartiers": df_q["name"].tolist(),
        "noms_sites": df_s["name"].tolist(),
        "risques": df_q["composite_risk"].astype(float).tolist(),
        "poids_pop": df_q["population_weight"].astype(float).tolist(),
        "df_quartiers": df_q,
        "df_sites": df_s,
        "distances_actives": mat_active,
        "distances_normales": mat_norm_eff,
        "distances_catastrophe": mat_dis_eff,
        "couts_normaux": couts_norm,
        "couts_catastrophe": couts_dis,
    }


if __name__ == "__main__":
    q_df, s_df, tn_df, td_df = generate_al_hoceima_files()
    print(f"Généré {len(q_df)} quartiers et {len(s_df)} sites candidats dans {DATA_DIR}")
    print(f"Matrices : {tn_df.shape}, {td_df.shape}")
