# Rapport décisionnel — Détection de fraude

**Date :** 24 décembre 2026

**Périmètre :** résultats exploratoires du projet personnel Fraud Detection

**Statut :** prototype de recherche; aucune recommandation de mise en production

## Synthèse pour décision

Le meilleur candidat parmi les 16 combinaisons testées est **XGBoost sans
rééquilibrage**, sélectionné sur les données de validation. Au seuil F1 retenu
(`0,2523`), il détecte 59 des 71 fraudes de validation et génère 2 fausses
alertes sur 42 488 transactions légitimes. L'average precision est de `0,8509`.

La validation walk-forward chronologique fournit un signal plus réaliste pour
des transactions futures : average precision moyenne `0,7489` (écart-type
`0,0238`) sur trois blocs futurs. Cette expérience ne couvre toutefois qu'environ
48 heures d'historique, avec peu de fraudes dans les périodes de calibration.
Elle ne suffit pas à démontrer la robustesse du modèle dans le temps.

**Décision proposée :** conserver ce modèle comme candidat de prototypage et
poursuivre les essais hors échantillon. Ne pas le considérer comme prêt pour
une décision opérationnelle. Les coûts métier réels ne sont pas connus; les
scénarios chiffrés ci-dessous sont exprimés en unités relatives, pas en euros.

## Résultats principaux

### Évaluation sur validation aléatoire

Le modèle a été entraîné sur `198 608` transactions puis sélectionné et calibré
sur `42 559` transactions de validation, dont 71 fraudes (prévalence `0,1668 %`).
Le seuil a été choisi en maximisant le F1 sur cette même validation.

| Indicateur au seuil retenu | Résultat |
|---|---:|
| Modèle | XGBoost sans rééquilibrage |
| Seuil de décision | 0,252282 |
| Average precision (AP) | 0,8509 |
| ROC-AUC | 0,9756 |
| Précision fraude | 0,9672 |
| Rappel fraude | 0,8310 |
| F1 fraude | 0,8939 |
| Fraudes détectées (TP) | 59 |
| Fraudes manquées (FN) | 12 |
| Fausses alertes (FP) | 2 |
| Transactions légitimes correctement écartées (TN) | 42 486 |

Matrice de confusion sur validation (lignes = classe réelle, colonnes = décision) :

| Réel \ Décision | Pas d'alerte | Alerte fraude |
|---|---:|---:|
| Pas fraude | 42 486 | 2 |
| Fraude | 12 | 59 |

Le modèle et le seuil ont été sélectionnés à partir de la validation; ces
résultats peuvent donc être optimistes. L'AP et la ROC-AUC mesurent le
classement des scores et ne dépendent pas du seuil; précision, rappel, F1 et
matrice de confusion dépendent du seuil choisi.

### Vérification temporelle

Le protocole walk-forward entraîne sur le passé, calibre le seuil sur une
période antérieure, puis évalue sur un bloc futur distinct.

| Résultat sur les blocs futurs | Moyenne | Écart-type |
|---|---:|---:|
| Average precision | 0,7489 | 0,0238 |
| ROC-AUC | 0,9697 | 0,0177 |

Les trois blocs futurs couvrent `219 552` transactions et 305 fraudes. Les
seuils F1 obtenus sur les périodes de calibration sont `0,0581`, `0,1651` et
`0,6235`. Cette variation souligne que le seuil calibré sur une période courte
ne doit pas être traité comme une constante universelle.

### Simulation de coûts hypothétiques

Faute d'estimations métier, la simulation pose `coût(FP) = 1` unité et fait
varier `coût(FN) / coût(FP)`. Le coût simulé est
`ratio × FN + FP`, calculé sur validation.

| Ratio FN/FP hypothétique | Seuil minimisant le coût | FN | FP | Coût simulé (unités) |
|---:|---:|---:|---:|---:|
| 1 | 0,6840 | 13 | 1 | 14 |
| 2 | 0,2523 | 12 | 2 | 26 |
| 5 | 0,2523 | 12 | 2 | 62 |
| 10 | 0,2523 | 12 | 2 | 122 |
| 20 | 0,2523 | 12 | 2 | 242 |
| 50 | 0,0211 | 10 | 58 | 558 |
| 100 | 0,0211 | 10 | 58 | 1 058 |

Ces nombres illustrent le compromis : quand le coût relatif d'une fraude
manquée augmente, le seuil peut baisser et le volume de fausses alertes
augmenter. Les unités ne sont ni des coûts observés ni une prévision financière.
La validation a également servi au choix du modèle et du seuil, donc cette
simulation n'est pas une confirmation indépendante.

## Limites à garder en tête

- **Pas de coûts réels :** les pertes évitées, taux de récupération, coût
  d'investigation et capacité de revue ne sont pas connus. La variable `Amount`
  a été transformée dans les partitions préparées; elle ne permet pas de
  convertir ces unités en argent.
- **Historique temporel court :** environ deux jours et seulement trois folds;
  la stabilité saisonnière et à long terme n'est pas établie.
- **Test déjà consulté :** un ancien run a rapporté AP `0,8214`, ROC-AUC
  `0,9676`, précision `0,9273`, rappel `0,7183`, F1 `0,8095` et la matrice
  `[[42 484, 4], [20, 51]]`. Il correspond au pointeur DVC
  `da6e27b24c240a745d2794fcae97e1b6.dir`, alors que les données préparées
  actuelles sont `e0189188eedb51e724fd58ae3fd4811d.dir`. **Ce résultat est
  historique, n'évalue pas le modèle courant et n'est pas un holdout
  indépendant** : l'ancien notebook de comparaison avait aussi un split qui
  chevauchait ces observations. Il ne faut pas le comparer aux métriques
  courantes comme s'il s'agissait du même protocole.
- **Fuite potentielle par sélection :** les 16 candidats et le seuil F1 ont été
  choisis sur la même validation aléatoire. Le walk-forward est plus informatif
  pour le futur, mais reste limité par sa courte durée.

## Décisions à obtenir avant toute mise en service

1. Faire estimer et approuver par les parties prenantes les coûts d'une fraude
   manquée et d'une fausse alerte, ainsi que la capacité quotidienne de revue.
2. Constituer un historique plus long et des périodes futures réservées, jamais
   utilisées pour entraîner le modèle, choisir le candidat ou calibrer le seuil.
3. Répéter une validation temporelle sur plusieurs périodes et documenter les
   variations du volume d'alertes, des fraudes capturées et des coûts.
4. Après seulement, définir les critères d'acceptation et la stratégie de
   surveillance avant un éventuel déploiement.

## Traçabilité

- Comparaison des modèles : expérience MLflow `fraud-detection-baseline`,
  meilleur run `9eac7595aebc451e93bcfae787c3c6ce`.
- Calibration du seuil : run `0995f2bac8bc4dc9937e2d1d3a742424`.
- Sensibilité des coûts sur validation : run
  `3bdfb6f59fb14efaa21bfdf8e2582ad5`.
- Validation temporelle : run `4624582d089844d2afbfa3db83ebf852`.
- DVC courant : `data/processed.dvc`, empreinte
  `e0189188eedb51e724fd58ae3fd4811d.dir`.
- Détails méthodologiques : [rapport technique](rapport_technique.md) et
  notebooks sources `notebooks/7_modelisation.ipynb`,
  `notebooks/8_optimization.ipynb`, `notebooks/10_analyse_sensibilite.ipynb`
  et `notebooks/11_validation_temporelle.ipynb` dans le dépôt.
