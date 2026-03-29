"""
Script d'évaluation du modèle CNN
"""

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from utils.data_loader import get_cifar10_datasets


# Classes CIFAR-10
CIFAR10_CLASSES = ['Avion', 'Automobile', 'Oiseau', 'Chat', 'Cerf',
                   'Chien', 'Grenouille', 'Cheval', 'Bateau', 'Camion']


def parse_args():
    parser = argparse.ArgumentParser(description="Évaluation du modèle CNN")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin du modèle sauvegardé")
    parser.add_argument("--batch_size", type=int, default=64, help="Taille des lots")
    parser.add_argument("--plot", action="store_true", help="Générer les graphiques")
    parser.add_argument("--save_fig", action="store_true", help="Sauvegarder les graphiques")
    return parser.parse_args()


def plot_confusion_matrix(y_true, y_pred, classes, save_path=None):
    """Affiche la matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Matrice de Confusion - CNN CIFAR-10')
    plt.xlabel('Prédictions')
    plt.ylabel('Valeurs réelles')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_predictions_examples(x_test, y_true, y_pred, classes, num_examples=10, save_path=None):
    """Affiche des exemples d'images avec leurs prédictions"""
    plt.figure(figsize=(15, 5))
    
    indices = np.random.choice(len(x_test), num_examples, replace=False)
    
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[idx])
        color = 'green' if y_true[idx] == y_pred[idx] else 'red'
        plt.title(f'Réel: {classes[y_true[idx]]}\nPrédit: {classes[y_pred[idx]]}',
                  color=color, fontsize=9)
        plt.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def main():
    args = parse_args()
    
    print("=" * 50)
    print("Évaluation du modèle CNN")
    print("=" * 50)
    
    # Chargement du modèle
    print(f"\n[1/3] Chargement du modèle : {args.checkpoint}")
    model = tf.keras.models.load_model(args.checkpoint)
    model.summary()
    
    # Chargement des données de test
    print("\n[2/3] Chargement des données de test...")
    _, _, test_dataset, (x_test, y_test) = get_cifar10_datasets(batch_size=args.batch_size)
    
    # Évaluation
    print("\n[3/3] Évaluation...")
    test_loss, test_acc = model.evaluate(test_dataset, verbose=1)
    print(f"\nRésultats sur le jeu de test :")
    print(f"  - Loss : {test_loss:.4f}")
    print(f"  - Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Prédictions
    print("\nGénération des prédictions...")
    y_pred_proba = model.predict(test_dataset)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Rapport de classification
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, target_names=CIFAR10_CLASSES))
    
    # Visualisations
    if args.plot:
        print("\nGénération des graphiques...")
        
        # Matrice de confusion
        plot_confusion_matrix(
            y_test, y_pred, CIFAR10_CLASSES,
            save_path="confusion_matrix_cnn.png" if args.save_fig else None
        )
        
        # Exemples de prédictions
        plot_predictions_examples(
            x_test, y_test, y_pred, CIFAR10_CLASSES,
            save_path="predictions_examples_cnn.png" if args.save_fig else None
        )
    
    print("\n✅ Évaluation terminée avec succès !")


if __name__ == "__main__":
    main()
