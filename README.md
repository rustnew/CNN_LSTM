# Projet Fil Rouge : Deep Learning - Classification d'Images & Prédiction de Séries Temporelles

<div align="center">

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.10+-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.21+-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.5+-11557C?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-1.3+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-0.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)

![Status](https://img.shields.io/badge/Status-Complété-success?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)
![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)

</div>

---

## 📌 Aperçu du Projet

Ce projet constitue une évaluation pratique des compétences en Deep Learning, combinant à la fois la vision par ordinateur et l'analyse de séries temporelles. L'objectif est de démontrer la capacité à concevoir, implémenter et évaluer des modèles de Deep Learning complets, tout en respectant les standards d'ingénierie logicielle.

**Deux missions indépendantes sont réalisées :**
- **Mission 1** : Classification d'images sur le jeu de données CIFAR-10 à l'aide d'un réseau de neurones convolutif (CNN).
- **Mission 2** : Prédiction de séries temporelles (météorologiques) à l'aide d'un réseau LSTM.

---

## 🎯 Objectifs du Projet

### Objectif Général
Passer de la théorie mathématique à l'ingénierie logicielle en construisant un projet Deep Learning complet, structuré selon les standards de l'industrie.

### Objectifs Spécifiques

| Mission | Objectif Technique | Objectif de Performance |
|:-------:|--------------------|-------------------------|
| **CNN - CIFAR-10** | Concevoir un classifieur d'images avec au moins 3 couches Conv2D, intégrant Data Augmentation et régularisation Dropout | Atteindre une précision (accuracy) ≥ 70% sur le jeu de test |
| **LSTM - Séries Temporelles** | Construire un modèle récurrent pour prédire la valeur future T+1 d'une série temporelle | Générer un graphique superposant prédictions et valeurs réelles avec une erreur MSE minimale |

### Objectifs d'Architecture Logicielle
- Structurer le code en modules Python réutilisables (modèles, utilitaires, scripts principaux)
- Utiliser exclusivement l'API Subclassing ou Fonctionnelle de Keras (pas de notebooks)
- Implémenter des pipelines de données performants avec `tf.data.Dataset`
- Sauvegarder et recharger les modèles pour l'évaluation

---

## 🏗️ Structure du Projet

```
projet-deep-learning/
│
├── data/                              # Données brutes
│   ├── cifar-10/                      # Données CIFAR-10 (téléchargées automatiquement)
│   └── weather/                       # Données météorologiques (Jena Climate)
│
├── models/                            # Définitions des architectures
│   ├── __init__.py
│   ├── cnn_model.py                   # Classe CustomCNN pour CIFAR-10
│   └── rnn_model.py                   # Modèle LSTM pour séries temporelles
│
├── utils/                             # Fonctions utilitaires
│   ├── __init__.py
│   ├── data_loader.py                 # Chargement et préparation des données
│   ├── preprocessing.py               # Normalisation et augmentation de données
│   └── visualization.py               # Courbes d'apprentissage, matrices de confusion
│
├── train.py                           # Script principal d'entraînement
├── evaluate.py                        # Script d'évaluation des modèles sauvegardés
├── requirements.txt                   # Dépendances du projet
├── .gitignore                         # Fichiers à ignorer par Git
└── README.md                          # Ce fichier
```

---

## ⚙️ Prérequis & Installation

### Environnement Recommandé
| Outil | Version |
|-------|---------|
| Python | 3.8 ou supérieur |
| pip | Dernière version |
| Git | Dernière version |

### Installation des Dépendances

1. **Cloner le dépôt**
```bash
git clone https://github.com/votre-username/projet-deep-learning.git
cd projet-deep-learning
```

2. **Créer un environnement virtuel (recommandé)**
```bash
# Sous Linux/Mac
python -m venv venv
source venv/bin/activate

# Sous Windows
python -m venv venv
venv\Scripts\activate
```

3. **Installer les dépendances**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

##  Mission 1 : Classification d'Images (CNN)

### Jeu de Données : CIFAR-10
CIFAR-10 est un jeu de données contenant 60 000 images couleur 32x32 réparties en 10 classes :

| Classe | Label | Classe | Label |
|--------|-------|--------|-------|
| ✈️ Avion | 0 | 🐕 Chien | 5 |
| 🚗 Automobile | 1 | 🐸 Grenouille | 6 |
| 🐦 Oiseau | 2 | 🐴 Cheval | 7 |
| 🐱 Chat | 3 | 🚢 Bateau | 8 |
| 🦌 Cerf | 4 | 🚚 Camion | 9 |

### Architecture du Modèle : CustomCNN

```python
# Résumé de l'architecture
CustomCNN
├── Data Augmentation (intégrée au modèle)
│   ├── RandomFlip(mode="horizontal")
│   └── RandomRotation(factor=0.1)
│
├── Bloc Convolutionnel 1
│   ├── Conv2D(32, 3x3, padding='same', activation='relu')
│   └── MaxPooling2D(2x2)
│
├── Bloc Convolutionnel 2
│   ├── Conv2D(64, 3x3, padding='same', activation='relu')
│   └── MaxPooling2D(2x2)
│
├── Bloc Convolutionnel 3
│   ├── Conv2D(128, 3x3, padding='same', activation='relu')
│   └── MaxPooling2D(2x2)
│
└── Classificateur
    ├── Flatten()
    ├── Dense(128, activation='relu')
    ├── Dropout(0.5)
    └── Dense(10, activation='softmax')
```

### Entraînement du Modèle CNN

```bash
# Exécuter l'entraînement du CNN
python train.py --model cnn --epochs 50 --batch_size 64 --augmentation
```

**Paramètres clés :**
| Paramètre | Valeur |
|-----------|--------|
| Optimiseur | Adam (learning_rate=0.001) |
| Fonction de perte | SparseCategoricalCrossentropy |
| Métrique | Accuracy |
| Callbacks | EarlyStopping (patience=5, restore_best_weights=True) |

### Évaluation du Modèle CNN

```bash
# Évaluer le modèle sur le jeu de test
python evaluate.py --model cnn --checkpoint models/saved/cnn_best.keras
```

---

##  Mission 2 : Prédiction de Séries Temporelles (LSTM)

### Jeu de Données : Jena Climate Dataset
Données météorologiques enregistrées toutes les 10 minutes à Iéna, Allemagne (2009-2016).  
**Variables utilisées** : température (T), pression atmosphérique (p), humidité relative (rh).

### Prétraitement des Données

| Étape | Description |
|-------|-------------|
| Fenêtrage temporel | `sequence_length = 120` (20 heures de données) |
| Normalisation | MinMaxScaler (mise à l'échelle entre 0 et 1) |
| Split | 70% entraînement, 20% validation, 10% test |

### Architecture du Modèle LSTM

```python
# Résumé de l'architecture
LSTM_Model
├── LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
├── LSTM(32, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)
├── Dense(16, activation='relu')
└── Dense(1, activation='linear')  # Prédiction T+1
```

### Entraînement du Modèle LSTM

```bash
# Exécuter l'entraînement du LSTM
python train.py --model lstm --epochs 100 --batch_size 32 --sequence_length 120
```

**Paramètres clés :**
| Paramètre | Valeur |
|-----------|--------|
| Optimiseur | Adam (learning_rate=0.001) |
| Fonction de perte | Mean Squared Error (MSE) |
| Métrique | Mean Absolute Error (MAE) |
| Callbacks | EarlyStopping (patience=10), ReduceLROnPlateau (patience=5, factor=0.5) |

### Évaluation du Modèle LSTM

```bash
# Évaluer et générer les graphiques
python evaluate.py --model lstm --checkpoint models/saved/lstm_best.keras --plot --save_fig
```

---

##  Résultats & Visualisations

### Mission 1 : CNN sur CIFAR-10

| Métrique | Valeur |
|----------|--------|
| **Accuracy (Test)** | ≥ 70% |
| **Loss (Validation)** | < 1.0 |
| **Temps d'entraînement** | Variable selon le hardware |

**Visualisations générées automatiquement :**
-  Courbes d'apprentissage (train_loss vs val_loss)
-  Matrice de confusion
-  Exemples d'images avec prédictions (correctes et erronées)

### Mission 2 : LSTM sur Séries Temporelles

| Métrique | Valeur |
|----------|--------|
| **MSE (Test)** | Variable selon la normalisation |
| **MAE (Test)** | Variable selon l'unité |
| **R² Score** | ≥ 0.85 (objectif) |

**Visualisations générées automatiquement :**
-  Courbes d'apprentissage (train_loss vs val_loss)
-  Superposition prédictions vs valeurs réelles (après inverse_transform)
-  Distribution des erreurs de prédiction

---

## 🔧 Utilisation des Scripts Principaux

### Script `train.py`

```bash
# Aide
python train.py --help

# Entraînement CNN avec augmentation
python train.py --model cnn --epochs 50 --batch_size 64 --augmentation

# Entraînement LSTM
python train.py --model lstm --epochs 100 --batch_size 32 --sequence_length 120
```

| Argument | Description | Valeurs possibles | Défaut |
|----------|-------------|-------------------|--------|
| `--model` | Type de modèle à entraîner | `cnn`, `lstm` | Obligatoire |
| `--epochs` | Nombre d'époques maximum | Entier | 50 |
| `--batch_size` | Taille des lots | Entier | 32 |
| `--augmentation` | Activer data augmentation (CNN) | Flag | False |
| `--sequence_length` | Longueur des séquences (LSTM) | Entier | 120 |
| `--validation_split` | Fraction pour validation | Float (0-1) | 0.2 |

### Script `evaluate.py`

```bash
# Évaluation CNN
python evaluate.py --model cnn --checkpoint models/saved/cnn_best.keras

# Évaluation LSTM avec visualisation
python evaluate.py --model lstm --checkpoint models/saved/lstm_best.keras --plot --save_fig
```

| Argument | Description | Défaut |
|----------|-------------|--------|
| `--model` | Type de modèle à évaluer | Obligatoire |
| `--checkpoint` | Chemin vers le modèle sauvegardé | Obligatoire |
| `--plot` | Générer les graphiques d'évaluation | False |
| `--save_fig` | Sauvegarder les graphiques dans `results/` | False |

---

##  Rapport de Projet

Le rapport final (PDF) est disponible dans le dossier `docs/` et contient :

| Section | Contenu |
|---------|---------|
| **Introduction** | Contexte, problématique et objectifs du projet |
| **Méthodologie** | Description détaillée des architectures CNN et LSTM avec `model.summary()` |
| **Résultats expérimentaux** | Courbes d'apprentissage (Train/Validation Loss), Matrice de confusion (CNN), Graphique prédictions vs réelles (LSTM) |
| **Discussion** | Analyse des performances, limitations et axes d'amélioration |
| **Conclusion** | Synthèse des acquis et compétences démontrées |

---

##  Dépendances (requirements.txt)

```txt
# Core Deep Learning
tensorflow>=2.10.0
keras>=2.10.0

# Data Processing
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0

# Visualization
matplotlib>=3.5.0
seaborn>=0.11.0

# Utilities
tqdm>=4.64.0
```

---

##  Technologies Utilisées

<div align="center">

| Domaine | Technologies |
|---------|--------------|
| **Framework Deep Learning** | TensorFlow, Keras |
| **Traitement de Données** | NumPy, Pandas, Scikit-Learn |
| **Visualisation** | Matplotlib, Seaborn |
| **Gestion de Version** | Git, GitHub |
| **Environnement** | Python 3.8+, pip, venv |

</div>

---

##  Contact & Informations

| Élément | Information |
|---------|-------------|
| 
| **Auteur** | [Team_1] |
| **Email** | [martialwato50@gmail.com] |
| **GitHub** | [https://github.com/votre-username/projet-deep-learning](https://github.com/votre-username/projet-deep-learning) |
| **Date de soumission** | Mars 2026 |
| **Version** | 1.0 |

---
