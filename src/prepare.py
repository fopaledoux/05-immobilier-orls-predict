"""Valide les données brutes et construit les jeux train, test et production."""

from pathlib import Path

import pandas as pd
import yaml

TARGET = "valeur_fonciere"
FEATURES = [
    "surface_reelle_bati",
    "type",
    "code_commune",
    "code_iris",
    "nombre_pieces_principales",
    "surface_terrain",
]
# Gardées pour l'analyse et le suivi, jamais utilisées comme entrées du modèle.
CONTEXT = ["id_mutation", "date_mutation", "annee", "nom_commune"]
ID_COLUMNS = {"id_mutation": str, "code_commune": str, "code_iris": str}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=ID_COLUMNS)


def add_quartier(sales: pd.DataFrame, quartiers: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le code IRIS de chaque vente (une vente a au plus un quartier)."""
    merged = sales.merge(quartiers, on="id_mutation", how="left", validate="one_to_one")
    # Le quartier est facultatif : une vente sans quartier reste exploitable.
    return merged.fillna({"code_iris": "inconnu"})


def validate(df: pd.DataFrame) -> None:
    """Arrête le pipeline si les données ne respectent pas le contrat attendu."""
    missing = set(FEATURES + CONTEXT + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"colonnes absentes : {sorted(missing)}")
    errors = []
    if df[FEATURES + [TARGET]].isna().any().any():
        errors.append("valeurs manquantes dans les entrées ou la cible")
    if df["id_mutation"].duplicated().any():
        errors.append("ventes en double")
    if not df["type"].isin(["Maison", "Appartement"]).all():
        errors.append("type de bien inconnu")
    if (df[[TARGET, "surface_reelle_bati"]] <= 0).any().any():
        errors.append("prix ou surface négatif ou nul")
    if errors:
        raise ValueError(" ; ".join(errors))


def split(df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    subset = df[df["annee"].isin(years)]
    if subset.empty:
        raise ValueError(f"aucune vente pour les années {years}")
    return subset[CONTEXT + FEATURES + [TARGET]].sort_values(["date_mutation", "id_mutation"])


def main() -> None:
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    raw = Path(params["data"]["raw_dir"])
    out = Path(params["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    quartiers = read_csv(raw / "ventes_quartiers.csv")
    history = add_quartier(read_csv(raw / "immobilier.csv"), quartiers)
    production = add_quartier(read_csv(raw / params["prepare"]["production_file"]), quartiers)
    validate(history)
    validate(production)

    datasets = {
        "train": split(history, params["prepare"]["train_years"]),
        "test": split(history, params["prepare"]["test_years"]),
        "production": split(production, sorted(production["annee"].unique())),
    }
    for name, data in datasets.items():
        data.to_csv(out / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
        print(f"{name}: {len(data)} ventes")


if __name__ == "__main__":
    main()
