# Industrialiser le scoring local

Cette première version propose deux interfaces locales : un scoring batch de
fichiers CSV et une API REST. Le prétraitement est inclus dans le bundle MLflow,
le classifieur XGBoost retenu est conservé tel quel et le seuil choisi sur
validation est appliqué aux deux interfaces. Le jeu de test n'est pas utilisé
pour empaqueter le modèle.

## Préparer l'environnement

Depuis la racine du projet, activer l'environnement Python puis installer les
dépendances :

```powershell
..\..\.env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
dvc pull data/raw/creditcard.csv.dvc data/processed.dvc
```

Le tracking MLflow utilise par défaut `mlflow.db` à la racine du projet. Si le
tracking est ailleurs, définir `MLFLOW_TRACKING_URI` avant les commandes.

## Empaqueter le modèle sélectionné

Les données doivent correspondre aux versions DVC enregistrées dans le run
source. Le script reconstruit le split train/validation, ajuste uniquement le
prétraitement sur train et vérifie que les transformations et probabilités de
validation correspondent au modèle sélectionné avant d'enregistrer un nouveau
run MLflow :

```powershell
fraud-package-model
```

La commande affiche l'URI `runs:/<run_id>/model` du bundle. Elle échoue si le
run sélectionné, le pointeur DVC, le prétraitement ou les probabilités ne
correspondent pas. Une nouvelle empreinte du code ou des pointeurs produit un
nouveau bundle; une exécution identique réutilise le run existant.

## Scoring batch CSV

Le CSV d'entrée doit contenir exactement `V1` à `V28` et `Amount`, avec une
ligne par transaction. Le fichier résultat conserve ces colonnes et ajoute la
probabilité, le seuil et la décision :

```powershell
$env:FRAUD_MODEL_URI = "runs:/<run_id>/model"
fraud-predict --input .\transactions.csv --output .\transactions_scorees.csv
```

`--model-uri` peut remplacer `FRAUD_MODEL_URI`. Les colonnes manquantes,
supplémentaires, non numériques ou contenant des valeurs infinies sont
refusées. La sortie ne peut pas écraser le fichier d'entrée.

## API REST locale

Dans le même terminal, configurer l'URI renvoyée par l'empaquetage puis lancer
le serveur, lié uniquement à la boucle locale :

```powershell
$env:FRAUD_MODEL_URI = "runs:/<run_id>/model"
uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

- `GET http://127.0.0.1:8000/health` vérifie que le modèle est chargé.
- `POST http://127.0.0.1:8000/predict` accepte un tableau `transactions` de
  1 à 1 000 objets JSON ayant les 29 variables requises.
- Les données invalides donnent une réponse HTTP 422.

Exemple de corps de requête (compléter toutes les variables) :

```json
{
  "transactions": [
    {
      "V1": 0.1,
      "V2": -0.2,
      "V3": 0.0,
      "V4": 0.0,
      "V5": 0.0,
      "V6": 0.0,
      "V7": 0.0,
      "V8": 0.0,
      "V9": 0.0,
      "V10": 0.0,
      "V11": 0.0,
      "V12": 0.0,
      "V13": 0.0,
      "V14": 0.0,
      "V15": 0.0,
      "V16": 0.0,
      "V17": 0.0,
      "V18": 0.0,
      "V19": 0.0,
      "V20": 0.0,
      "V21": 0.0,
      "V22": 0.0,
      "V23": 0.0,
      "V24": 0.0,
      "V25": 0.0,
      "V26": 0.0,
      "V27": 0.0,
      "V28": 0.0,
      "Amount": 12.5
    }
  ]
}
```

Cette API est destinée à l'apprentissage et aux essais locaux : elle n'a pas
d'authentification, de journalisation métier ni de déploiement de production.

## Lancer l'API et l'interface avec Docker Compose

Empaqueter d'abord le modèle depuis l'environnement local; cette commande
exporte le modèle portable et ses dépendances d'inférence dans `docker/model/`.
Le conteneur installe uniquement ces dépendances, sans embarquer le tracking
MLflow complet :

```powershell
fraud-package-model
docker compose up --build
```

Ouvrir l'interface analyste sur `http://127.0.0.1:8501`. L'API est disponible
sur `http://127.0.0.1:8000` et sa documentation interactive sur
`http://127.0.0.1:8000/docs`. Les deux ports sont publiés uniquement sur la
boucle locale; l'interface appelle l'API via le réseau privé Compose.

Arrêter les services avec :

```powershell
docker compose down
```

Le modèle est copié dans l'image à sa construction. Après un nouvel export,
relancer `docker compose up --build` pour intégrer le bundle actualisé.

## Vérifications

Depuis la racine du projet :

```powershell
ruff check fraud_detection tests
pytest
```
