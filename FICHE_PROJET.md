# Fiche projet - FOPA Dorcel et LATOUNDJI Farouck

## 1. Objectif métier

Aider un particulier ou un agent immobilier à estimer le prix d'un bien dans le Loiret, avec sa marge d'erreur et la tendance des prix de la commune.

## 2. Jeu de données

- Source : DVF (ventes immobilières du Loiret), validée par le formateur
- Volume : 46 022 ventes de 2021 à 2025 et 3 841 au 1er semestre 2026, 15 colonnes
- Cible : `valeur_fonciere`, régression
- Particularités : GPS manquant sur 1 011 ventes de 2021-2025 et sur toute l'année 2026 ; 4 ventes sans quartier ; 108 communes sur 325 avec moins de 30 ventes en cinq ans ; `prix_m2` à exclure (fuite de la cible)
- Versionné avec DVC : oui, hash `2902f0e99e551ca54d92d0de8c81c791.dir` (`data/raw`)

## 3. Métrique cible

- Métrique principale : erreur absolue médiane en %
- Seuil d'acceptation : Un modèle est accepté si son erreur médiane est ≤ 18 % sur le test 2025 et si la couverture de la fourchette est entre 0,75 et 0,85.
- Justification : Notre Ridge de référence est à 19,11 % et notre meilleur modèle à 16,55 %. Un seuil entre les deux montre que le modèle fait mieux que la référence. La couverture est déjà bonne sur nos 4 runs (0,81 environ)

## 4. Stratégie de déploiement envisagée

- Shadow : le nouveau modèle reçoit le trafic en parallèle sans répondre aux clients
- Justification : une mauvaise estimation coûte cher et le prix réel n'est connu qu'après la vente
- Rollback prévu : déplacer l'alias du Model Registry vers la version précédente

## 5. Répartition dans le groupe

| Brique | Responsable |
|---|---|
| Structure, données, DVC (jour 1) | FOPA Dorcel |
| Entraînement, MLflow, registre (jour 2) | LATOUNDJI Farouck |
| Déploiement et monitoring (jours suivants) | à répartir |

## 6. Risques identifiés

- Peu de ventes dans les petites communes : s'appuyer sur la tendance du département et élargir la fourchette.
- Évolution du marché : rejouer 2026 pour mesurer l'erreur et la dérive, alerter au-delà du seuil.
- Accès aux données entre deux PC : stockage DVC partagé sur Drive et procédure dans le README.
