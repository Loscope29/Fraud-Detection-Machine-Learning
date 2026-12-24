# Règles de code et de présentation des notebooks

Ces règles s'appliquent à tous les notebooks de ce dossier. Ils doivent former
un parcours cohérent, du nettoyage des données jusqu'à l'évaluation finale.

## Code lisible

- Écrire un code simple, explicite et facile à comprendre pour une personne qui
  découvre le projet.
- Choisir des noms de variables et de fonctions descriptifs et conserver les
  mêmes noms pour les mêmes concepts dans tous les notebooks.
- Découper les traitements en étapes courtes et ordonnées. Éviter les cellules
  trop longues, les raccourcis obscurs et la duplication de logique.
- Ajouter des commentaires dans le code seulement lorsqu'ils clarifient une
  décision ou une étape qui ne serait pas évidente à la lecture.

## État en mémoire et sorties

- Avant d'utiliser un objet, vérifier qu'il a été créé ou chargé dans la session
  courante, et que son contenu correspond bien à l'étape attendue. Ne pas
  dépendre implicitement d'une exécution antérieure ou d'un ordre d'exécution
  différent de celui du notebook.
- Après chaque cellule qui crée ou transforme des données ou un modèle, vérifier
  dans la session le résultat réellement obtenu : type, dimensions, colonnes,
  valeurs manquantes ou métrique pertinente selon l'objet. Ne pas se contenter
  de supposer que l'affectation a produit le résultat attendu.
- Garder des sorties utiles et maîtrisées. Pour les grands objets, afficher un
  aperçu et des contrôles synthétiques plutôt que tout le contenu.
- Toute sortie utile doit être accompagnée d'une explication en texte Markdown,
  dans la cellule qui la précède ou dans une cellule immédiatement après :
  préciser ce qui a été vérifié, ce que le résultat signifie et quelle étape
  effectuer ensuite. Si le résultat ne permet pas de poursuivre, indiquer le
  contrôle ou la correction à faire avant de continuer.
- Après une modification du code, réexécuter les cellules concernées dans
  l'ordre et vérifier que leurs sorties correspondent au code actuel. Effacer
  les sorties devenues obsolètes.

## Cohérence entre notebooks

- Lire les notebooks comme un parcours unique : chaque notebook doit annoncer
  son objectif, reprendre les données ou artefacts produits précédemment et
  expliquer clairement ce qu'il transmet au suivant.
- Respecter l'ordre des étapes et éviter de refaire silencieusement un
  traitement déjà réalisé. Si une étape dépend d'un résultat précédent,
  l'indiquer et vérifier que cet artefact existe avant de l'utiliser.
- Expliquer les décisions importantes et les résultats de façon à rendre
  compréhensible la logique globale du projet sans devoir deviner les liens
  entre les notebooks.
- Terminer chaque notebook par une section Markdown « Bilan et suite » qui
  résume son objectif, les étapes réalisées et les résultats importants, puis
  indique précisément quoi faire ensuite. Nommer le notebook ou l'étape
  suivante et préciser les données ou artefacts à reprendre; s'il reste un
  contrôle ou une action préalable, le signaler explicitement.

## Stack technique du projet

- **Python 3.11.9 et Jupyter** : utiliser l'environnement du projet et garder
  les notebooks exécutables dans l'ordre, du début à la fin.
- **Pandas et NumPy** : charger, contrôler et transformer les données. Vérifier
  les dimensions, les types, les colonnes et les valeurs manquantes après les
  étapes importantes.
- **scikit-learn, imbalanced-learn et XGBoost** : construire les prétraitements,
  les pipelines et les modèles. Garder les transformations apprises dans le
  pipeline ajusté sur les données d'entraînement afin d'éviter les fuites de
  données.
- **Matplotlib, Seaborn et Plotly** : produire des graphiques lisibles,
  titrés et légendés; expliquer en Markdown le constat principal et son
  implication pour l'étape suivante.
- **MLflow, suivi des expériences et modèles** : utiliser l'expérience du projet
  pour enregistrer les paramètres, les métriques et les artefacts utiles de
  chaque exécution. Nommer les exécutions de façon compréhensible et comparer
  les modèles à partir des mêmes données et critères. Ne pas enregistrer de
  secrets ni de données sensibles dans les paramètres ou artefacts.
- **Métriques de détection de fraude** : comme les classes sont déséquilibrées,
  ne pas juger un modèle à l'accuracy seule. Rapporter au minimum l'average
  precision (aire précision-rappel), le ROC-AUC, la précision, le rappel, le
  F1 et la matrice de confusion (TP, FP, FN, TN). Pour les seuils de décision,
  expliquer le compromis entre faux positifs et fraudes manquées; inclure les
  coûts métier lorsqu'ils sont définis. Choisir le modèle et le seuil à partir
  de la validation, puis réserver le jeu de test à l'évaluation finale.
- **DVC, versionnement des données** : suivre les données et jeux préparés avec
  DVC, et vérifier que les fichiers nécessaires sont récupérés et correspondent
  à la version attendue avant leur utilisation. Garder dans Git les fichiers de
  suivi DVC et la configuration utile, pas les gros fichiers de données eux-mêmes.
- **Git, versionnement du code** : versionner les notebooks, le code, les
  configurations et les fichiers de suivi DVC. Les résultats d'une expérience
  doivent pouvoir être reliés à la version du code et des données qui les a
  produits. Ne pas commiter de secrets, de données sensibles ou d'artefacts
  volumineux non prévus pour Git.
- **Ruff, pytest, uv et MkDocs** : utiliser Ruff pour vérifier/formater le code
  Python, pytest pour les tests, uv pour l'environnement et les dépendances, et
  MkDocs pour la documentation du projet. Ne pas introduire d'outil ou de
  dépendance supplémentaire sans nécessité.