"""Entraîne un modèle de prix immobilier et trace le run dans MLflow.

Exemples :
    uv run python -m src.train_mlflow --model ridge --run-name ridge-reference
    uv run python -m src.train_mlflow --model rf --n-estimators 300 --max-depth 20 --run-name rf-300-d20
    uv run python -m src.train_mlflow --model hgb --learning-rate 0.05 --max-iter 500 --run-name hgb-lr005-it500
"""

import argparse
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre graphique, on écrit seulement des PNG
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.prepare import FEATURES, TARGET

EXPERIMENT = "immobilier-loiret"
CATEGORICAL = ["type", "code_commune", "code_iris"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
DTYPES = {"code_commune": str, "code_iris": str, "id_mutation": str}
INTERVAL = 0.80  # la fourchette doit contenir le vrai prix 8 fois sur 10
SEED = 42
# MLflow 3 enregistre les modèles scikit-learn avec skops, qui refuse au rechargement
# les types qu'on ne lui a pas déclarés. Ceux-ci viennent des arbres de scikit-learn.
SKOPS_TRUSTED = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]


def load(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, dtype=DTYPES)
    return df[FEATURES], df[TARGET]


def build_model(args) -> Pipeline:
    if args.model == "ridge":
        # Référence simple : régression linéaire sur les variables encodées.
        prep = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
        ])
        regressor = Ridge(alpha=args.alpha)
    else:
        # Les arbres n'ont pas besoin de one-hot : un numéro par catégorie suffit.
        # max_categories=250 regroupe les quartiers rares (le gradient boosting en accepte 255 au plus).
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, max_categories=250)
        prep = ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", encoder, CATEGORICAL),
        ])
        if args.model == "rf":
            regressor = RandomForestRegressor(
                n_estimators=args.n_estimators, max_depth=args.max_depth,
                min_samples_leaf=args.min_samples_leaf, n_jobs=-1, random_state=SEED,
            )
        else:
            regressor = HistGradientBoostingRegressor(
                learning_rate=args.learning_rate, max_iter=args.max_iter,
                max_depth=args.max_depth, categorical_features=[3, 4, 5], random_state=SEED,
            )
    # On apprend log(prix) : les erreurs deviennent relatives (10 % sur 100 k€ = 10 % sur 500 k€).
    model = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", prep), ("model", model)])


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "inconnu"


def dvc_hashes() -> dict[str, str]:
    """Version des données : brutes (data/raw.dvc) et préparées (dvc.lock, étape prepare)."""
    raw = yaml.safe_load(Path("data/raw.dvc").read_text(encoding="utf-8"))["outs"][0]["md5"]
    lock = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8"))
    processed = lock["stages"]["prepare"]["outs"][0]["md5"]
    return {"dvc_data_hash": raw, "dvc_processed_hash": processed}


def metrics(y_true, y_pred) -> dict[str, float]:
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "median_ape_pct": float(np.median(ape) * 100),  # métrique principale du projet
        "share_within_20pct": float((ape <= 0.20).mean()),
    }


def interval_bounds(pipe, X_train, y_train) -> tuple[float, float]:
    """Fourchette à 80 % par prédiction conforme : écarts (en log) observés hors échantillon."""
    oof = cross_val_predict(pipe, X_train, y_train, cv=KFold(3, shuffle=True, random_state=SEED))
    log_ratio = np.log(y_train) - np.log(oof)
    alpha = (1 - INTERVAL) / 2
    return float(np.quantile(log_ratio, alpha)), float(np.quantile(log_ratio, 1 - alpha))


def plot_pred_vs_true(y_true, y_pred, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, np.quantile(y_true, 0.99)]
    ax.plot(lim, lim, color="red", linewidth=1, label="prédiction parfaite")
    ax.set(xlim=lim, ylim=lim, xlabel="Prix réel (€)", ylabel="Prix prédit (€)",
           title="Prédit vs réel (test 2025)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_residuals(y_true, y_pred, path: Path) -> None:
    pct = (y_pred - y_true) / y_true * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, pct, s=4, alpha=0.3)
    axes[0].axhline(0, color="red", linewidth=1)
    axes[0].set(ylim=(-100, 100), xlabel="Prix prédit (€)", ylabel="Erreur (%)",
                title="Résidus selon le prix prédit")
    axes[1].hist(pct.clip(-100, 100), bins=60)
    axes[1].set(xlabel="Erreur (%)", ylabel="Ventes", title="Distribution des erreurs")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["ridge", "rf", "hgb"], required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--alpha", type=float, default=1.0, help="ridge")
    p.add_argument("--n-estimators", type=int, default=200, help="rf")
    p.add_argument("--min-samples-leaf", type=int, default=2, help="rf")
    p.add_argument("--max-depth", type=int, default=None, help="rf et hgb")
    p.add_argument("--learning-rate", type=float, default=0.1, help="hgb")
    p.add_argument("--max-iter", type=int, default=300, help="hgb")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    processed = Path(params["data"]["processed_dir"])
    X_train, y_train = load(processed / "train.csv")
    X_test, y_test = load(processed / "test.csv")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=args.run_name) as run:
        hyper = {k: v for k, v in vars(args).items() if k != "run_name"}
        mlflow.log_params(hyper)
        mlflow.log_params({
            "git_commit": git_commit(),
            **dvc_hashes(),
            "train_years": params["prepare"]["train_years"],
            "test_years": params["prepare"]["test_years"],
            "n_train": len(X_train),
            "n_test": len(X_test),
            "target_transform": "log1p",
        })
        mlflow.set_tags({"auteur": "Farouck", "jour": "2", "modele": args.model})

        pipe = build_model(args)
        low, high = interval_bounds(pipe, X_train, y_train)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        results = metrics(y_test.to_numpy(), y_pred)
        lower, upper = y_pred * np.exp(low), y_pred * np.exp(high)
        results["interval_coverage"] = float(((y_test >= lower) & (y_test <= upper)).mean())
        mlflow.log_params({"interval_log_low": round(low, 4), "interval_log_high": round(high, 4)})
        mlflow.log_metrics(results)

        out = Path("reports") / args.run_name
        out.mkdir(parents=True, exist_ok=True)
        plot_pred_vs_true(y_test.to_numpy(), y_pred, out / "pred_vs_reel.png")
        plot_residuals(y_test.to_numpy(), y_pred, out / "residus.png")
        mlflow.log_artifacts(str(out), artifact_path="plots")

        signature = infer_signature(X_test.head(100), y_pred[:100])
        info = mlflow.sklearn.log_model(
            pipe, name="model", signature=signature, input_example=X_test.head(5),
            skops_trusted_types=SKOPS_TRUSTED,
        )
        # Lien run -> modèle, utilisé par register_best.py pour enregistrer le bon modèle.
        mlflow.set_tag("model_uri", info.model_uri)

        print(f"run {run.info.run_id} ({args.run_name})")
        for k, v in results.items():
            print(f"  {k}: {v:,.3f}")


if __name__ == "__main__":
    main()