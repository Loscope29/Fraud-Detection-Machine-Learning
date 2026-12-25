# Détection de fraudes par carte bancaire

Projet personnel de machine learning consacré à la détection de transactions
frauduleuses. Il met en pratique le versionnement des données avec DVC, le suivi
des expériences et des modèles avec MLflow, puis le service du modèle avec une
API FastAPI, une interface Streamlit et Docker Compose.

> **Statut :** projet d’apprentissage et d’expérimentation. Les évaluations
> s’appuient sur les partitions documentées dans les rapports; les hypothèses
> de coûts sont simulées et ne constituent pas des coûts métier observés. Le
> modèle n’est pas validé pour une mise en production.

## Présentation du projet

La détection de fraude est un problème de classification fortement déséquilibré :
les fraudes représentent environ **0,17 %** des transactions de ce jeu de
données. L’objectif du projet est de construire un parcours reproductible, de
la préparation des données jusqu’au scoring, tout en comparant le compromis
entre fraudes détectées et fausses alertes.

Le projet compare **16 combinaisons supervisées** (régression logistique, arbre
de décision, Random Forest et XGBoost avec quatre stratégies de gestion du
déséquilibre), puis ajoute **Isolation Forest** comme référence non
supervisée. Les expériences et artefacts sont suivis dans MLflow; DVC versionne
les données. Le modèle probabiliste sélectionné est ensuite empaqueté pour
l’inférence via FastAPI et une interface Streamlit, exécutables avec Docker
Compose.

### Résultats expérimentaux

Le meilleur candidat supervisé est **XGBoost sans rééquilibrage**, sélectionné
sur validation. Au seuil F1 calibré de `0,252282`, voici ses résultats sur les
**42 559** transactions de validation (dont 71 fraudes) :

| Métrique | Résultat |
|---|---:|
| Average precision | 0,8509 |
| ROC-AUC | 0,9756 |
| Précision fraude | 0,9672 |
| Rappel fraude | 0,8310 |
| F1 | 0,8939 |
| Matrice de confusion (TN / FP / FN / TP) | 42 486 / 2 / 12 / 59 |

Une validation temporelle walk-forward sur trois blocs futurs donne une
average precision moyenne de **0,7489 ± 0,0238** et une ROC-AUC de
**0,9697 ± 0,0177**. Elle porte sur 219 552 transactions et 305 fraudes, mais
couvre seulement environ 48 heures d’historique.

Isolation Forest sert de point de comparaison non supervisé : son average
precision est de **0,1427** sur la même validation, inférieure à celle du
candidat supervisé. Son score d’anomalie n’est pas une probabilité et n’est
pas pris en charge par le pipeline d’inférence actuel.

**Interprétation :** le seuil et le candidat supervisé ont été choisis à partir
de la validation, donc les métriques aléatoires peuvent être optimistes. Le
modèle courant n’a pas été évalué sur un jeu test indépendant; la validation
temporelle reste courte. Ces résultats illustrent une démarche et ne prouvent
pas une performance opérationnelle. Voir les [rapports décisionnel et
technique](#rapports-et-documentation) pour le protocole, les matrices et les
limites détaillées.

### Démarche et compétences mises en œuvre

- Préparation et séparation des données, avec prévention des fuites entre
  entraînement, validation et test.
- Comparaison de modèles sous fort déséquilibre et analyse des métriques
  adaptées (average precision, précision, rappel, F1 et matrices de confusion).
- Suivi des expériences et modèles avec MLflow; versionnement des données avec
  DVC.
- Packaging reproductible du modèle, validation du schéma d’entrée et
  exposition du scoring avec FastAPI.
- Interface analyste avec Streamlit et exécution conteneurisée avec Docker
  Compose.

## Parcours du projet

1. Les pointeurs DVC identifient les versions des données brutes et préparées.
2. Les notebooks servent à explorer les données, comparer les modèles, choisir
   un seuil et évaluer les résultats.
3. MLflow conserve les expériences, les artefacts et le pipeline retenu.
4. `fraud-package-model` vérifie les données et le pipeline sélectionnés, puis
   exporte un bundle portable pour l’inférence.
5. FastAPI et Streamlit utilisent ce bundle pour scorer et examiner des CSV.

Le contrat d’inférence attend exactement 29 variables numériques : `V1` à
`V28` et `Amount`. La cible `Class` sert à l’entraînement et à l’évaluation;
elle ne doit pas figurer dans le CSV à scorer.

## Structure

```text
data/
  raw/creditcard.csv.dvc       # pointeur DVC des données brutes
  processed.dvc                # pointeur DVC des données préparées
fraud_detection/
  api.py                       # API FastAPI
  inference.py                 # chargement et scoring du modèle
  package_model.py             # validation et export du bundle
  preprocessing.py             # prétraitement inclus dans le pipeline
  streamlit_app.py             # interface analyste
  assets/                      # styles de l’interface
notebooks/                     # analyses et modélisation
tests/                         # tests automatisés
docker-compose.yml             # services API et interface
Dockerfile                     # image commune aux deux services
docs/docs/                     # guide et rapports
```

Le bundle d’inférence est généré dans `docker/model/` et ignoré par Git. Il
faut l’exporter avant de construire l’image Docker.

## Installation locale

Utiliser **Python 3.11.9** (la version déclarée par le projet), puis depuis la
racine du dépôt :

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux (Bash)

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dans les deux cas, vérifier que `python --version` indique bien `3.11.9`.
Restaurer les données suivies par DVC si elles ne sont pas déjà présentes
localement :

```bash
dvc status
dvc pull data/raw/creditcard.csv.dvc data/processed.dvc
```

Un accès au remote DVC utilisé par le projet est nécessaire si les données ne
sont pas dans le cache local. Les paramètres et identifiants propres à la
machine ne doivent pas être ajoutés au dépôt.

Par défaut, MLflow utilise la base SQLite `mlflow.db` à la racine du projet.
Pour utiliser un autre tracking server, définir `MLFLOW_TRACKING_URI` dans le
terminal avant les commandes concernées.

PowerShell :

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

Bash :

```bash
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

## Exporter le modèle sélectionné

Depuis la racine du projet, après restauration des données :

```bash
fraud-package-model
```

La commande vérifie la cohérence des pointeurs DVC, du prétraitement et des
probabilités sur la validation, puis affiche l’URI MLflow du bundle. Elle
génère également `docker/model/` et ses dépendances d’inférence. Le jeu de test
n’est pas utilisé pour empaqueter le modèle.

## Scoring d’un CSV

Le fichier doit contenir les 29 variables numériques requises, sans `Class`,
sans index ajouté et sans colonnes supplémentaires. L’URI du modèle est celle
affichée par `fraud-package-model` :

```powershell
$env:FRAUD_MODEL_URI = "runs:/<run_id>/model"
fraud-predict --input .\transactions.csv --output .\transactions_scorees.csv
```

Bash (Linux) :

```bash
export FRAUD_MODEL_URI="runs:/<run_id>/model"
fraud-predict --input ./transactions.csv --output ./transactions_scorees.csv
```

`--model-uri` peut remplacer `FRAUD_MODEL_URI`. Le CSV de sortie conserve les
variables et ajoute `fraud_probability`, `decision_threshold` et `is_fraud`.
Les schémas invalides, valeurs manquantes ou non numériques sont refusés; le
fichier de sortie ne peut pas écraser le fichier d’entrée.

## Lancer l’API et l’interface séparément

Dans un premier terminal, démarrer l’API locale :

```powershell
$env:FRAUD_MODEL_URI = "runs:/<run_id>/model"
uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

Bash (Linux) :

```bash
export FRAUD_MODEL_URI="runs:/<run_id>/model"
uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

Dans un second terminal, démarrer Streamlit :

```powershell
streamlit run fraud_detection/streamlit_app.py `
  --server.address=127.0.0.1 --server.port=8501 `
  --theme.base=light --theme.primaryColor=#E1A923 `
  --theme.backgroundColor=#F2F6FB --theme.secondaryBackgroundColor=#E6EDF5 `
  --theme.textColor=#22314A "--theme.font=sans serif"
```

La même commande fonctionne sous Bash :

```bash
streamlit run fraud_detection/streamlit_app.py \
  --server.address=127.0.0.1 --server.port=8501 \
  --theme.base=light --theme.primaryColor=#E1A923 \
  --theme.backgroundColor=#F2F6FB --theme.secondaryBackgroundColor=#E6EDF5 \
  --theme.textColor=#22314A "--theme.font=sans serif"
```

- Interface : <http://127.0.0.1:8501>
- Vérification de santé : <http://127.0.0.1:8000/health>
- Documentation interactive de l’API : <http://127.0.0.1:8000/docs>

L’interface permet d’importer un CSV, de lancer le scoring, d’examiner les
transactions signalées et de télécharger le fichier enrichi. L’API accepte
jusqu’à 1 000 transactions par requête; les entrées invalides renvoient HTTP
422.

## Lancer avec Docker Compose

Depuis la racine du projet, générer d’abord le bundle, puis construire et
démarrer les deux services :

```powershell
fraud-package-model
docker compose up --build
```

Sous Bash, les commandes sont identiques :

```bash
fraud-package-model
docker compose up --build
```

Ouvrir l’interface sur <http://127.0.0.1:8501>. L’API est exposée sur
<http://127.0.0.1:8000>; l’interface la contacte via le réseau privé Compose.
Les ports de l’hôte sont publiés uniquement sur la boucle locale.

Arrêter les services :

```powershell
docker compose down
```

Sous Bash :

```bash
docker compose down
```

Après un nouvel export du modèle, reconstruire l’image avec
`docker compose up --build` pour intégrer le bundle actualisé.

## Rapports et documentation

- [Rapport décisionnel](docs/docs/rapport_decisionnel.md) — résultats,
  validation temporelle, scénarios de coûts et limites d’interprétation.
- [Rapport technique](docs/docs/rapport_technique.md) — données, protocole,
  comparaison des modèles, métriques détaillées et traçabilité.
- [Guide de démarrage et d’industrialisation](docs/docs/getting-started.md).

## Tests

```bash
python -m ruff check fraud_detection tests
python -m pytest -q
```

Pour consulter la documentation locale, sous PowerShell :

```powershell
Push-Location docs
mkdocs serve
```

Sous Bash :

```bash
cd docs
mkdocs serve
```

Construire la documentation avec vérification stricte (depuis `docs/`, sous
PowerShell ou Bash) :

```bash
mkdocs build --strict
```
