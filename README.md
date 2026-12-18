# Estimation immobilière dans le Loiret

Pipeline MLOps qui estime le prix d'une maison ou d'un appartement du Loiret, avec une marge d'erreur, et anticipe l'évolution des prix par commune. Il s'adresse aux particuliers et aux agents immobiliers.

**Équipe :** FOPA Dorcel (jour 1) et LATOUNDJI Farouck (jour 2).

## Objectifs

| Élément | Choix |
|---|---|
| Entrées | surface, type, commune, quartier (facultatif), nombre de pièces, surface du terrain |
| Sorties | prix estimé, fourchette contenant le vrai prix 8 fois sur 10, tendance de la commune à 12 mois |
| Métrique | erreur absolue médiane en % (seuil fixé après le modèle de référence) |
| Métriques de contrôle | couverture réelle de la fourchette (cible 80 %), part des estimations à moins de 20 % du vrai prix |
| Déploiement | shadow, retour arrière par l'alias du Model Registry |
| Alertes | Alertmanager et e-mail |

Pour les communes avec peu de ventes, la tendance du département est utilisée et ajustée seulement quand les ventes suffisent.

## Données

Ventes immobilières du Loiret (DVF), versionnées avec DVC et stockées sur Google Drive.

| Fichier (`data/raw/`) | Lignes | Contenu |
|---|---|---|
| `immobilier.csv` | 46 022 | ventes 2021 à 2025 |
| `immobilier_2026s1.csv` | 3 841 | ventes du 1er semestre 2026 |
| `ventes_quartiers.csv` | 49 863 | quartier (IRIS) de chaque vente |
| `communes_loiret.csv` | 325 | contours des communes (WKT) |
| `quartiers_loiret.csv` | 444 | contours des quartiers (WKT) |

L'étape `prepare` valide les données et produit dans `data/processed/` :

- `train.csv` : 2021 à 2024 ;
- `test.csv` : 2025 ;
- `production.csv` : 2026, jamais vu à l'entraînement, rejoué pour mesurer l'erreur et la dérive.

**À ne pas utiliser comme entrées :** `prix_m2` (calculé à partir du prix à prédire) et les coordonnées GPS (absentes en 2026). Les quelques ventes sans quartier ont `code_iris = inconnu`.

## Installation

Il faut [uv](https://docs.astral.sh/uv/) et Git. uv installe Python 3.12 si besoin.

```powershell
git clone https://github.com/fopaledoux/05-immobilier-orls-predict.git
```

```powershell
cd 05-immobilier-orls-predict
```

```powershell
uv sync
```

## Accès aux données sur Google Drive

DVC a besoin d'un identifiant OAuth Google, propre au projet. Il n'est **jamais** ajouté à Git.

À faire une seule fois par l'équipe, dans [Google Cloud Console](https://console.cloud.google.com/) :

1. créer un projet et activer **Google Drive API** ;
2. configurer l'écran de consentement (externe) et ajouter les deux membres comme utilisateurs de test ;
3. créer un identifiant **OAuth** de type **Application de bureau** ;
4. partager le dossier Drive `dvc-immobilier-orls-predict` avec l'autre membre, en **Éditeur**.

Sur chaque PC (les deux valeurs se transmettent en privé) :

```powershell
uv run dvc remote modify --local drive gdrive_client_id "VOTRE_CLIENT_ID"
```

```powershell
uv run dvc remote modify --local drive gdrive_client_secret "VOTRE_CLIENT_SECRET"
```

Puis récupérer les données (le navigateur s'ouvre pour autoriser l'accès) :

```powershell
uv run dvc pull
```

Tant que l'application Google reste en mode test, l'autorisation expire au bout de 7 jours : il suffit de la redonner.

## Reproduire le pipeline

```powershell
uv run dvc repro
```

Tests :

```powershell
uv run pytest
```

## Structure

```
data/         données brutes et préparées (DVC)
src/          train_mlflow.py, register_best.py
app/          service FastAPI
docker/       Dockerfile et docker-compose
monitoring/   Prometheus, Grafana, Alertmanager
configs/      configurations complémentaires
params.yaml   paramètres du pipeline
dvc.yaml      étapes du pipeline
```


## Suivi des expériences (MLflow)

Lancer le serveur (à laisser ouvert) :

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Interface : http://127.0.0.1:5000. Expérience : `immobilier-loiret`.

Entraîner un modèle (un run nommé par commande) :

```powershell
uv run python -m src.train_mlflow --model hgb --learning-rate 0.05 --max-iter 500 --run-name hgb-lr005-it500
```

Chaque run enregistre les hyperparamètres, le commit Git (`git_commit`), la version des données (`dvc_data_hash` pour `data/raw`, `dvc_processed_hash` pour `data/processed`), les métriques (RMSE, MAE, R², erreur médiane en %, part à moins de 20 %, couverture de la fourchette à 80 %), les graphiques prédit/réel et résidus, et le modèle.

### Résultats (test 2025)

| Run | Modèle | Erreur médiane (%) | RMSE (€) | MAE (€) | R² | Couverture 80 % |
|---|---|---|---|---|---|---|
| `ridge-reference` | Ridge (référence) | 19,11 | 67 537 | 42 226 | 0,588 | 0,815 |
| `rf-300-d20` | Random forest | 17,33 | 61 932 | 39 574 | 0,653 | 0,816 |
| `hgb-lr005-it500` | Gradient boosting | 16,55 | 58 841 | 37 550 | 0,687 | 0,812 |
| `hgb-lr01-it300-d8` | Gradient boosting | 16,70 | 58 802 | 37 583 | 0,687 | 0,810 |

**Seuil d'acceptation :** erreur médiane ≤ 18 % et couverture entre 75 et 85 %.

### Model Registry

Enregistrer le meilleur run (plus petite erreur médiane) avec l'alias `@staging` :

```powershell
uv run python -m src.register_best
```

Modèle `immobilier-loiret`, version 1 (`@staging`), issu du run `hgb-lr005-it500`. Il se charge avec `models:/immobilier-loiret@staging`.

MLflow est local : `mlflow.db` et `mlartifacts/` ne sont pas versionnés. Sur un autre PC, relancer le serveur, les runs, puis `register_best`.

## Reste à faire (Jour 2)

- [ ] Étape `train` ajoutée à `dvc.yaml`, section `train` dans `params.yaml` (facultatif)
- [ ] `uv run dvc push`, puis commit et push