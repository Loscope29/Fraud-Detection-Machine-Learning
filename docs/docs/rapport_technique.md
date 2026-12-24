# Rapport technique — Détection de fraude

**Date :** 24 décembre 2026

**Projet :** Fraud Detection

**Expérience MLflow :** `fraud-detection-baseline`

**Statut :** résultats expérimentaux; le modèle courant n'a pas été évalué sur un
jeu test indépendant.

## 1. Résumé technique

Le pipeline courant retire les doublons exacts, crée un split stratifié
train/validation/test 70/15/15, winsorise `Amount` à partir de bornes IQR
calculées sur train et ajuste `RobustScaler` sur toutes les variables
explicatives de train. Les artefacts préparés sont suivis par DVC.

Parmi les 16 combinaisons de quatre modèles et quatre stratégies de
déséquilibre, `xgboost__none` a la meilleure AP sur validation (`0,8509`). Le
seuil F1 sélectionné sur cette validation est `0,252282`; à ce seuil, la
matrice de confusion validation est TN=42 486, FP=2, FN=12, TP=59.

Le modèle courant **n'a pas été évalué à nouveau sur test**. Le run de test
historique référence une version DVC antérieure; ses scores ne s'appliquent pas
aux données et au modèle courants.

## 2. Données et partitions

| Source / partition | Lignes | Fraudes | Prévalence | Notes |
|---|---:|---:|---:|---|
| CSV brut | 284 807 | 492 | 0,1727 % | Données originales suivies séparément par DVC |
| Après déduplication exacte | 283 726 | 473 | 0,1667 % | 1 081 lignes identiques retirées |
| Train | 198 608 | 331 | 0,1667 % | Entraînement des modèles |
| Validation | 42 559 | 71 | 0,1668 % | Comparaison des modèles et calibration du seuil |
| Test préparé courant | 42 559 | 71 | 0,1668 % | Réservé; non utilisé pour évaluer le modèle courant |

Le jeu brut contient les colonnes `Time`, `V1`–`V28`, `Amount` et `Class`.
`Time` est utilisé pour ordonner les observations dans la validation temporelle,
mais est exclu des 29 variables du modèle de classification.

### Prétraitement courant

1. Convertir `Time` au format date ISO intermédiaire en secondes écoulées depuis
   la première observation.
2. Retirer les duplications exactes en conservant la première occurrence.
3. Créer un split stratifié 70/15/15 avec `random_state=42`.
4. Calculer les bornes IQR de winsorisation d'`Amount` sur train uniquement.
5. Ajuster `RobustScaler` sur `Time`, `V1`–`V28` et `Amount` du train; appliquer
   les mêmes paramètres à validation et test. Ne pas transformer `Class`.
6. Exporter `data/processed/{train,validation,test}.csv`.

Les modèles de classification utilisent `V1`–`V28` et `Amount` (29 variables).
Les pipelines de rééquilibrage n'appliquent le sampler qu'au train; SMOTE et la
régression logistique incluent une standardisation dans le pipeline de modèle.

## 3. Comparaison des 16 candidats

Toutes les métriques ci-dessous sont calculées sur la validation au seuil fixe
`0,5`. AP et ROC-AUC évaluent le classement; précision, rappel, F1 et les
comptes de la matrice dépendent du seuil. La matrice est fournie sous la forme
`TN / FP / FN / TP`.

| Run | AP | ROC-AUC | Précision | Rappel | F1 | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|
| `xgboost__none` | 0,8509 | 0,9756 | 0,9831 | 0,8169 | 0,8923 | 42 487 / 1 / 13 / 58 |
| `random_forest__none` | 0,8393 | 0,9772 | 0,9167 | 0,7746 | 0,8397 | 42 483 / 5 / 16 / 55 |
| `xgboost__class_weight` | 0,8377 | 0,9814 | 0,4336 | 0,8732 | 0,5794 | 42 407 / 81 / 9 / 62 |
| `random_forest__class_weight` | 0,8355 | 0,9777 | 0,7792 | 0,8451 | 0,8108 | 42 471 / 17 / 11 / 60 |
| `random_forest__smote` | 0,8233 | 0,9831 | 0,6452 | 0,8451 | 0,7317 | 42 455 / 33 / 11 / 60 |
| `decision_tree__none` | 0,8180 | 0,9521 | 0,8906 | 0,8028 | 0,8444 | 42 481 / 7 / 14 / 57 |
| `logistic_regression__none` | 0,7659 | 0,9844 | 0,8364 | 0,6479 | 0,7302 | 42 479 / 9 / 25 / 46 |
| `logistic_regression__class_weight` | 0,7321 | 0,9758 | 0,0593 | 0,9014 | 0,1112 | 41 472 / 1 016 / 7 / 64 |
| `xgboost__smote` | 0,7237 | 0,9779 | 0,1718 | 0,8592 | 0,2864 | 42 194 / 294 / 10 / 61 |
| `logistic_regression__smote` | 0,7197 | 0,9733 | 0,0547 | 0,9014 | 0,1031 | 41 381 / 1 107 / 7 / 64 |
| `random_forest__random_undersampling` | 0,6843 | 0,9748 | 0,0556 | 0,8873 | 0,1046 | 41 417 / 1 071 / 8 / 63 |
| `xgboost__random_undersampling` | 0,6177 | 0,9787 | 0,0471 | 0,9155 | 0,0896 | 41 173 / 1 315 / 6 / 65 |
| `decision_tree__smote` | 0,4947 | 0,9353 | 0,0352 | 0,8873 | 0,0677 | 40 760 / 1 728 / 8 / 63 |
| `decision_tree__class_weight` | 0,4792 | 0,8987 | 0,0862 | 0,8732 | 0,1570 | 41 831 / 657 / 9 / 62 |
| `logistic_regression__random_undersampling` | 0,4217 | 0,9697 | 0,0427 | 0,9155 | 0,0815 | 41 029 / 1 459 / 6 / 65 |
| `decision_tree__random_undersampling` | 0,0714 | 0,9519 | 0,0164 | 0,9296 | 0,0323 | 38 539 / 3 949 / 5 / 66 |

Le sous-échantillonnage et les stratégies de pondération augmentent ici souvent
le rappel au seuil `0,5`, au prix d'un grand nombre de fausses alertes. Le
classement par AP et le comportement opérationnel au seuil fixe sont deux
critères distincts.

## 4. Modèle et calibration retenus

### Configuration XGBoost

| Paramètre | Valeur |
|---|---:|
| Famille / stratégie | `XGBClassifier` / aucune correction |
| Variables | `V1`–`V28`, `Amount` (29) |
| `random_state` | 42 |
| `n_estimators` | 100 |
| `max_depth` | 4 |
| `learning_rate` | 0,1 |
| `subsample` | 0,8 |
| `colsample_bytree` | 0,8 |
| `scale_pos_weight` | 1,0 |
| `eval_metric` | `logloss` |
| `tree_method` | `hist` |

### Métriques du modèle sélectionné

| Métrique | Seuil 0,5 | Seuil F1 calibré 0,252282 |
|---|---:|---:|
| Average precision | 0,8509 | 0,8509 |
| ROC-AUC | 0,9756 | 0,9756 |
| Précision | 0,9831 | 0,9672 |
| Rappel | 0,8169 | 0,8310 |
| F1 | 0,8923 | 0,8939 |
| TN | 42 487 | 42 486 |
| FP | 1 | 2 |
| FN | 13 | 12 |
| TP | 58 | 59 |

La calibration réduit d'une unité les fraudes manquées et ajoute une fausse
alerte par rapport au seuil `0,5`. Comme le choix du modèle et l'optimisation
F1 utilisent tous deux validation, le seuil n'est pas confirmé hors échantillon.

### Matrice de confusion au seuil calibré

| Réel \ Décision | Pas d'alerte | Alerte fraude |
|---|---:|---:|
| Pas fraude | TN = 42 486 | FP = 2 |
| Fraude | FN = 12 | TP = 59 |

## 5. Validation temporelle walk-forward

Le notebook `11_validation_temporelle.ipynb` repart des données brutes
dédupliquées, ordonne les timestamps et construit trois folds à fenêtres
croissantes. Chaque fold réserve les 20 % de timestamps les plus récents de son
historique pour calibrer les seuils; l'évaluation se fait sur le bloc futur
suivant. `Time` ne sert pas de variable au modèle.

| Fold | Train : lignes / fraudes | Calibration : lignes / fraudes | Futur : lignes / fraudes | AP futur | ROC-AUC futur | Seuil F1 calibré | F1 futur à ce seuil | FP / FN futurs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 152 / 148 | 15 022 / 20 | 79 700 / 103 | 0,7304 | 0,9499 | 0,0581 | 0,7742 | 11 / 31 |
| 2 | 110 813 / 234 | 33 061 / 37 | 63 601 / 104 | 0,7405 | 0,9841 | 0,1651 | 0,6347 | 81 / 18 |
| 3 | 162 373 / 338 | 45 102 / 37 | 76 251 / 98 | 0,7758 | 0,9752 | 0,6235 | 0,7586 | 10 / 32 |

Agrégé sur les trois blocs futurs au seuil F1 calibré, la matrice est TN =
219 145, FP = 102, FN = 81, TP = 224. Au seuil `0,5`, elle est TN = 219 197,
FP = 50, FN = 94, TP = 211. L'AP moyenne est `0,7489 ± 0,0238` et la ROC-AUC
moyenne `0,9697 ± 0,0177`.

Les 20 à 37 fraudes des fenêtres de calibration et la variation des seuils
montrent une incertitude importante. Les trois blocs se situent dans un
historique d'environ 48 heures : ces folds ne valident ni la saisonnalité ni la
stabilité à long terme.

## 6. Analyse de sensibilité des coûts

### Validation aléatoire

Simulation `ratio × FN + FP`, avec coût(FP) égal à une unité. Résultats sur la
validation qui a également servi à sélectionner le modèle et le seuil.

| Ratio FN/FP | Seuil optimal | FN | FP | Coût (unités) | Coût relatif / 10 000 transactions |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,6840 | 13 | 1 | 14 | 3,2896 |
| 2 | 0,2523 | 12 | 2 | 26 | 6,1092 |
| 5 | 0,2523 | 12 | 2 | 62 | 14,5680 |
| 10 | 0,2523 | 12 | 2 | 122 | 28,6661 |
| 20 | 0,2523 | 12 | 2 | 242 | 56,8622 |
| 50 | 0,0211 | 10 | 58 | 558 | 131,1121 |
| 100 | 0,0211 | 10 | 58 | 1 058 | 248,5961 |

### Blocs futurs temporels

Coût relatif agrégé par 10 000 transactions futures, coût(FP)=1. Les seuils
F1/coût sont calibrés fold par fold sur des fenêtres antérieures.

| Ratio FN/FP | Seuil 0,5 | Seuil F1 calibré | Seuil coût calibré |
|---:|---:|---:|---:|
| 1 | 6,5588 | 8,3352 | 8,1074 |
| 2 | 10,8403 | 12,0245 | 12,0245 |
| 5 | 23,6846 | 23,0925 | 22,0449 |
| 10 | 45,0918 | 41,5391 | 37,9409 |
| 20 | 87,9063 | 78,4324 | 68,4576 |
| 50 | 216,3497 | 189,1124 | 160,2354 |
| 100 | 430,4220 | 373,5789 | 310,5415 |

Ces unités ne comprennent ni les pertes monétaires des transactions, ni les
remboursements, ni le coût de revue. Les deux simulations sont des scénarios
mathématiques et non une estimation métier.

## 7. Test historique et indépendance

Un ancien run de test a été enregistré sous l'ID MLflow
`7bef1d531d5840209423890e91b4a55e` avec le pointeur DVC
`da6e27b24c240a745d2794fcae97e1b6.dir`. Il rapporte AP `0,8214`, ROC-AUC
`0,9676`, précision `0,9273`, rappel `0,7183`, F1 `0,8095` et :

| Réel \ Décision | Pas d'alerte | Alerte fraude |
|---|---:|---:|
| Pas fraude | 42 484 | 4 |
| Fraude | 20 | 51 |

Le pointeur des données préparées courant est désormais
`e0189188eedb51e724fd58ae3fd4811d.dir`. Le run ancien précède ce changement de
données et son test a déjà été examiné; l'ancien notebook comparatif utilisait
un split qui chevauchait ses observations. Ces chiffres sont donc **historiques
uniquement** : ils ne mesurent pas le modèle courant et ne constituent pas une
estimation indépendante. Les cellules du notebook d'évaluation restent
volontairement non exécutées pour cette version.

## 8. Reproductibilité et traçabilité

### Identifiants DVC et MLflow

| Élément | Identifiant / valeur |
|---|---|
| Données brutes DVC (`data/raw/creditcard.csv`) | `e90efcb83d69faf99fcab8b0255024de` |
| Données préparées DVC (`data/processed`) | `e0189188eedb51e724fd58ae3fd4811d.dir` |
| Run modèle `xgboost__none` | `9eac7595aebc451e93bcfae787c3c6ce` |
| Run calibration du seuil | `0995f2bac8bc4dc9937e2d1d3a742424` |
| Run sensibilité des coûts | `3bdfb6f59fb14efaa21bfdf8e2582ad5` |
| Run validation temporelle et coûts | `4624582d089844d2afbfa3db83ebf852` |
| Run test historique (ancienne version DVC) | `7bef1d531d5840209423890e91b4a55e` |

Le remote DVC configuré dans ce projet est local à la machine; il ne constitue
pas une sauvegarde ou un partage distant portable tant qu'il n'est pas déplacé
vers un stockage accessible et sauvegardé.

### Environnement constaté

| Outil / bibliothèque | Version |
|---|---:|
| Python | 3.11.9 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.0 |
| imbalanced-learn | 0.14.2 |
| XGBoost | 3.2.0 |
| MLflow | 3.19.0 |

### Parcours de reproduction

1. Activer l'environnement `.env` du projet.
2. Depuis la racine du dépôt, exécuter `dvc status`. Si les artefacts manquent,
   restaurer les données avec `dvc pull`; vérifier de nouveau que le statut est
   propre avant d'exécuter les notebooks.
3. Exécuter dans l'ordre `1_nettoyage_des_donnees.ipynb`,
   `2_EDA.ipynb`, `3_origine_doublons.ipynb`,
   `4_comparaision_Amount.ipynb`, `5_preprocessing.ipynb`,
   `6_baseline.ipynb`, `7_modelisation.ipynb`,
   `8_optimization.ipynb`, puis les analyses `10` et `11`.
4. Ne pas exécuter `9_evaluation.ipynb` sur le test actuel pour choisir ou
   ajuster le modèle. Réserver un nouveau bloc temporel futur pour une
   évaluation indépendante.

## 9. Limites avant industrialisation

- Stabiliser un protocole temporel sur un historique beaucoup plus long et
  inclure davantage de périodes et de fraudes de calibration.
- Définir les coûts, les seuils de capacité d'investigation et les critères
  d'acceptation avec les parties prenantes.
- Constituer un jeu futur indépendant et l'évaluer une seule fois après gel du
  modèle, du prétraitement et du seuil.
- Spécifier le contrat d'entrée (29 variables après préparation), la validation
  de schéma, le calcul reproductible des transformations et le suivi de la
  dérive avant toute mise en service.
