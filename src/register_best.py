"""Enregistre le meilleur run de l'expérience dans le Model Registry et lui pose l'alias @staging.

Meilleur = plus petite erreur absolue médiane en % (métrique principale du projet).
    uv run python -m src.register_best
"""

import os

import mlflow
from mlflow import MlflowClient

from src.train_mlflow import EXPERIMENT

MODEL_NAME = "immobilier-loiret"
METRIC = "median_ape_pct"
ALIAS = "staging"


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED' and tags.model_uri != ''",
        order_by=[f"metrics.{METRIC} ASC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("aucun run terminé dans l'expérience")
    best = runs[0]
    name = best.info.run_name
    print(f"meilleur run : {name} ({best.info.run_id}), {METRIC} = {best.data.metrics[METRIC]:.2f} %")

    version = mlflow.register_model(best.data.tags["model_uri"], MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    client.set_model_version_tag(MODEL_NAME, version.version, "run_name", name)
    print(f"{MODEL_NAME} version {version.version} -> @{ALIAS}")


if __name__ == "__main__":
    main()