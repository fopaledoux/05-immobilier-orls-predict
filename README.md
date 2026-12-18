# Estimation immobilière dans le Loiret

Estimer le prix d'une maison ou d'un appartement du Loiret, avec une marge d'erreur, pour les particuliers et les agents immobiliers. C'est un projet MLOps : l'objectif est un pipeline fiable et reproductible autour d'un modèle raisonnable.

**Équipe :** FOPA Dorcel et LATOUNDJI Farouck.

## En bref

```
Données (DVC + Google Drive) → préparation → entraînement (MLflow) → Model Registry (@staging)
```

| Brique | État |
|---|---|
| Données versionnées, préparation et contrôles | fait |
| Entraînement, suivi MLflow, modèle au registre | fait |
| API FastAPI (`/predict`, `/metrics`) et Docker | à faire |
| Prometheus, Grafana, alertes e-mail, runbook | à faire |
| Tendance des prix par commune à 12 mois | à faire |

## Démarrage rapide

Les commandes se lancent en PowerShell, à la racine du projet.

### 1. Obtenir les accès (nouveau membre)

À demander à un membre de l'équipe :

- être ajouté comme collaborateur du dépôt GitHub ;
- recevoir en **Éditeur** le dossier Drive `dvc-immobilier-orls-predict` ;
- être ajouté aux utilisateurs de test du projet Google Cloud ;
- recevoir en privé l'**ID client** et le **code secret** OAuth.

Il faut aussi [Git](https://git-scm.com/) et [uv](https://docs.astral.sh/uv/). uv installe Python 3.12 si besoin.

### 2. Installer

```powershell
git clone https://github.com/fopaledoux/05-immobilier-orls-predict.git
```

```powershell
cd 05-immobilier-orls-predict
```

```powershell
uv sync
```

### 3. Récupérer les données

```powershell
uv run dvc remote modify --local drive gdrive_client_id "VOTRE_CLIENT_ID"
```

```powershell
uv run dvc remote modify --local drive gdrive_client_secret "VOTRE_CLIENT_SECRET"
```

```powershell
uv run dvc pull
```

Le navigateur s'ouvre pour autoriser l'accès. Ces deux valeurs restent dans `.dvc/config.local`, ignoré par Git.

### 4. Vérifier

```powershell
uv run pytest
```

### 5. Lancer le serveur MLflow (terminal 1, à laisser ouvert)

L'entraînement en a besoin.

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Le démarrage peut prendre une minute. Interface : http://127.0.0.1:5000

### 6. Exécuter le pipeline (terminal 2)

Préparer les données et entraîner le modèle :

```powershell
uv run dvc repro -f train
```

Enregistrer le meilleur run avec l'alias `@staging` :

```powershell
uv run python -m src.register_best
```

L'enregistrement peut prendre une à deux minutes.

**C'est réussi si** l'interface MLflow montre un run `dvc-train` dans l'expérience `immobilier-loiret`, et le modèle `immobilier-loiret` avec l'alias `staging`.

## Essayer d'autres modèles

Serveur MLflow lancé, chaque commande crée un run. Modèles possibles : `ridge`, `rf`, `hgb`.

```powershell
uv run python -m src.train_mlflow --model rf --n-estimators 300 --max-depth 20 --run-name rf-300-d20
```

Puis relancer `src.register_best` : il enregistre une nouvelle version à partir du run qui a la plus petite erreur médiane.

## Données

Ventes immobilières du Loiret (DVF).

| Fichier (`data/raw/`) | Lignes | Contenu |
|---|---|---|
| `immobilier.csv` | 46 022 | ventes 2021 à 2025 |
| `immobilier_2026s1.csv` | 3 841 | ventes du 1er semestre 2026 |
| `ventes_quartiers.csv` | 49 863 | quartier (IRIS) de chaque vente |
| `communes_loiret.csv` | 325 | contours des communes (WKT) |
| `quartiers_loiret.csv` | 444 | contours des quartiers (WKT) |

`src/prepare.py` contrôle les données et les découpe dans `data/processed/` :

| Fichier | Années | Usage |
|---|---|---|
| `train.csv` | 2021 à 2024 | entraînement |
| `test.csv` | 2025 | évaluation |
| `production.csv` | 2026 | réservé au suivi (erreur et dérive), jamais à l'entraînement |

**Entrées du modèle :** surface, type, commune, quartier, nombre de pièces, surface du terrain. **Cible :** `valeur_fonciere`.

**À ne pas utiliser :** `prix_m2` (calculé à partir du prix) et les coordonnées GPS (absentes en 2026). Une vente sans quartier a `code_iris = inconnu`.

## Modèle et résultats

Métrique principale : erreur absolue médiane en %. Résultats sur les ventes de 2025 :

| Run | Modèle | Erreur médiane (%) | RMSE (€) | MAE (€) | R² | Couverture 80 % |
|---|---|---|---|---|---|---|
| `ridge-reference` | Ridge (référence) | 19,11 | 67 537 | 42 226 | 0,588 | 0,815 |
| `rf-300-d20` | Random forest | 17,33 | 61 932 | 39 574 | 0,653 | 0,816 |
| `hgb-lr005-it500` | Gradient boosting | 16,55 | 58 841 | 37 550 | 0,687 | 0,812 |
| `hgb-lr01-it300-d8` | Gradient boosting | 16,70 | 58 802 | 37 583 | 0,687 | 0,810 |

**Seuil d'acceptation :** erreur médiane ≤ 18 % et couverture entre 75 et 85 %. `register_best` ne le vérifie pas automatiquement : le contrôler avant d'utiliser une version.

**Fourchette à 80 % :** elle n'est pas incluse dans le modèle enregistré. Ses bornes sont dans les paramètres du run, `interval_log_low` et `interval_log_high` : prix bas = prix × exp(borne basse), prix haut = prix × exp(borne haute).

Chaque run enregistre les hyperparamètres, le commit Git, la version des données, les métriques, les graphiques et le modèle. MLflow reste local : `mlflow.db` et `mlartifacts/` ne sont pas dans Git, chaque PC recrée ses runs.

## Structure

```
data/         données brutes et préparées (DVC)
src/          prepare.py, train_mlflow.py, register_best.py
tests/        tests de la préparation
docs/         captures d'écran
app/          service FastAPI (à venir)
docker/       Dockerfile et docker-compose (à venir)
monitoring/   Prometheus, Grafana, Alertmanager (à venir)
params.yaml   découpage des données
dvc.yaml      étapes du pipeline
```

## Contribuer

1. Partir de `main` à jour : `git switch main`, puis `git pull`.
2. Créer une branche : `git switch -c ma-branche`.
3. Lancer `uv run pytest` avant de commiter.
4. Si les données ont changé : `uv run dvc add data/raw`, puis `uv run dvc push`.
5. Pousser la branche et ouvrir une pull request. L'autre membre relit avant la fusion.

Ajouter une bibliothèque avec `uv add nom`. Garder les versions de `cryptography` et `pyopenssl`, nécessaires à DVC Drive.

## En cas de problème

| Problème | Solution |
|---|---|
| `dvc pull` refuse l'accès | vérifier le partage du dossier, les identifiants et les utilisateurs de test |
| Autorisation Google expirée (au bout de 7 jours en mode test) | relancer la commande et autoriser à nouveau |
| L'entraînement ne se connecte pas à MLflow | démarrer le serveur (étape 5) |
| `No module named src` | se placer à la racine du projet |
| Port 5000 occupé | lancer le serveur avec `--port 5001`, puis `$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"` dans le terminal 2 |
