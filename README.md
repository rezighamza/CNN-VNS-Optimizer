# Optimisation des Hyperparamètres de CNN avec la Recherche Locale (VNS)

Ce projet, présenté par F1-MAX, explore l'utilisation de la métaheuristique **Variable Neighborhood Search (VNS)** pour l'optimisation automatique des hyperparamètres des Réseaux de Neurones Convolutifs (CNN). L'objectif est de trouver une configuration de réseau performante en combinant vitesse de convergence et coût de calcul réduit, tout en évitant les optima locaux.

## Table des Matières
- [Contexte et Problématique](#-contexte-et-problématique)
- [Notre Solution : Variable Neighborhood Search (VNS)](#-notre-solution--variable-neighborhood-search-vns)
- [Les Notebooks](#-les-notebooks)
- [Comment Exécuter les Notebooks](#-comment-exécuter-les-notebooks)
  - [Option 1 : Google Colab (Recommandé)](#option-1--google-colab-recommandé)
  - [Option 2 : En Local](#option-2--en-local)
- [Détails de l'Implémentation](#-détails-de-limplémentation)
- [Résultats Obtenus](#-résultats-obtenus)
- [Perspectives](#-perspectives)

## Contexte et Problématique

Le réglage des hyperparamètres d'un CNN (taux d'apprentissage, architecture, fonctions d'activation, etc.) est une tâche cruciale qui influence fortement sa performance. Ce processus manuel est souvent long, empirique et coûteux en temps et en expertise. Les méthodes classiques comme le *Grid Search* ou le *Random Search* deviennent rapidement inefficaces face à la taille de l'espace de recherche.

**Problématique :** *Comment optimiser efficacement les hyperparamètres des CNN en combinant performance, vitesse de convergence et coût de calcul réduit, tout en évitant les optima locaux ?*

## Notre Solution : Variable Neighborhood Search (VNS)

Nous avons choisi d'implémenter la **Variable Neighborhood Search (VNS)**, une métaheuristique de recherche locale. Le VNS alterne systématiquement entre différents voisinages pour explorer la solution courante, combinant deux stratégies clés :
-   **Intensification** : Explorer en profondeur un voisinage prometteur.
-   **Diversification** : Changer de structure de voisinage pour s'échapper des optima locaux.

## Les Notebooks

Ce dépôt contient deux implémentations sous forme de Jupyter Notebooks :

1.  **`v1_basic_vns.ipynb`**: Une première version simple et fonctionnelle de l'algorithme VNS. Idéal pour comprendre les concepts de base.

2.  **`v2_advanced_vns.ipynb`**: Une version améliorée et plus robuste. Elle inclut :
    -   La parallélisation des évaluations avec `ThreadPoolExecutor`.
    -   Un logging détaillé des configurations testées.
    -   La visualisation de la progression de l'optimisation.
    -   Un mécanisme adaptatif pour prioriser les voisinages prometteurs.


## Comment Exécuter les Notebooks

### Option 1 : Google Colab (Recommandé)
C'est la manière la plus simple. Aucun besoin d'installation locale !
1.  Cliquez sur l'un des badges "Open in Colab" ci-dessus.
2.  Le notebook s'ouvrira directement dans Google Colab.
3.  Vous pouvez exécuter les cellules une par une en utilisant **Maj + Entrée**.

### Option 2 : En Local
1.  **Cloner le dépôt :**
    ```bash
    git clone https://github.com/rezighamza/CNN-VNS-Optimizer.git
    cd cnn-vns-optimizer
    ```

2.  **Créer un environnement virtuel et l'activer (recommandé) :**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Sur Windows: venv\Scripts\activate
    ```

3.  **Installer les dépendances :**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Lancer JupyterLab :**
    ```bash
    jupyter lab
    ```

5.  Votre navigateur s'ouvrira avec l'interface JupyterLab. Naviguez dans le dossier `src/` et ouvrez le notebook de votre choix (`v1_basic_vns.ipynb` or `v2_advanced_vns.ipynb`).

## Détails de l'Implémentation

- **Représentation des Architectures**: Chaque architecture est un dictionnaire Python structuré.
- **Espace de Recherche**: Un dictionnaire définit les valeurs possibles pour chaque hyperparamètre.
- **Voisinages**: Un voisinage est défini par un groupe d'hyperparamètres. Un voisin est généré en modifiant un seul hyperparamètre.
- **Fonction d'Évaluation**: Un modèle Keras est construit, entraîné brièvement avec **Early Stopping**, et sa `val_accuracy` est utilisée comme score.

## Résultats Obtenus

Les tests ont été menés sur les datasets **MNIST** et **CIFAR-10**.

-   **Sur MNIST**, notre VNS atteint **98.56%** de précision, surpassant les méthodes classiques (SA, GA) et égalant des méthodes populationnelles plus coûteuses.
-   **Sur CIFAR-10**, notre VNS atteint **80.74%**, démontrant son efficacité sur des problèmes plus complexes avec des ressources limitées.
perparamètres du VNS** lui-même.