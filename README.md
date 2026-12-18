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
src/          préparation, puis entraînement et dérive
app/          service FastAPI
docker/       Dockerfile et docker-compose
monitoring/   Prometheus, Grafana, Alertmanager
configs/      configurations complémentaires
params.yaml   paramètres du pipeline
dvc.yaml      étapes du pipeline
```

## Jour 2 (Farouck)

- [ ] `uv add scikit-learn mlflow`
- [ ] `src/train.py` : modèle de référence, puis gradient boosting ou random forest
- [ ] Fourchette à 80 % (régression quantile ou prédiction conforme)
- [ ] Runs MLflow : paramètres, métriques, artefacts
- [ ] Modèle enregistré dans le Model Registry avec l'alias `@staging`
- [ ] Étape `train` ajoutée à `dvc.yaml`, section `train` dans `params.yaml`
- [ ] Fixer le seuil d'acceptation et compléter ce README
- [ ] `uv run dvc push`, puis commit et push

MLflow en local n'est pas partagé par Git : chaque PC régénère ses runs en relançant le pipeline.
