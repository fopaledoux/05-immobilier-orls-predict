import pandas as pd
import pytest

from src.prepare import CONTEXT, FEATURES, TARGET, add_quartier, split, validate


def sale(**changes):
    row = {
        "id_mutation": "1", "date_mutation": "2024-01-02", "annee": 2024,
        "nom_commune": "Orléans", "code_commune": "45234", "code_iris": "452340101",
        "type": "Maison", "surface_reelle_bati": 90.0,
        "nombre_pieces_principales": 4.0, "surface_terrain": 300.0, TARGET: 180000.0,
    }
    return pd.DataFrame([{**row, **changes}])


def test_valid_sale_passes():
    validate(sale())


@pytest.mark.parametrize("changes", [
    {"type": "Garage"}, {"surface_reelle_bati": 0}, {TARGET: -1}, {"code_commune": None},
])
def test_invalid_sale_is_rejected(changes):
    with pytest.raises(ValueError):
        validate(sale(**changes))


def test_quartier_is_attached_by_sale_id():
    sales = sale().drop(columns="code_iris")
    quartiers = pd.DataFrame({"id_mutation": ["1"], "code_iris": ["452340101"]})
    assert add_quartier(sales, quartiers)["code_iris"].tolist() == ["452340101"]


def test_split_keeps_requested_years_and_drops_leaking_columns():
    df = pd.concat([sale(), sale(id_mutation="2", annee=2025)]).assign(prix_m2=2000.0)
    result = split(df, [2025])
    assert result["id_mutation"].tolist() == ["2"]
    assert list(result.columns) == CONTEXT + FEATURES + [TARGET]


def test_sale_without_quartier_is_kept():
    sales = sale().drop(columns="code_iris")
    quartiers = pd.DataFrame({"id_mutation": ["2"], "code_iris": ["452340101"]})
    assert add_quartier(sales, quartiers)["code_iris"].tolist() == ["inconnu"]
