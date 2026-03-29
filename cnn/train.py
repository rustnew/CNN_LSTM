"""
Script d'entraînement du modèle CNN sur CIFAR-10
"""

import os
import argparse
import tensorflow as tf
from tensorflow.keras import losses, optimizers, callbacks

from models.cnn_model import get_cnn_model
from utils.data_loader import get_cifar10_datasets
from utils.visualization import plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement du modèle CNN")
    parser.add_argument("--epochs", type=int, default=50, help="Nombre d'époques")
    parser.add_argument("--batch_size", type=int, default=64, help="Taille des lots")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Taux d'apprentissage")
    parser.add_argument("--augmentation", action="store_true", help="Activer data augmentation")
    parser.add_argument("--save_dir", type=str, default="models/saved", help="Dossier de sauvegarde")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Créer le dossier de sauvegarde
    os.makedirs(args.save_dir, exist_ok=True)
    
    print("=" * 50)
    print("Entraînement du modèle CNN sur CIFAR-10")
    print("=" * 50)
    print(f"Paramètres :")
    print(f"  - Époques : {args.epochs}")
    print(f"  - Batch size : {args.batch_size}")
    print(f"  - Learning rate : {args.learning_rate}")
    print(f"  - Data augmentation : {args.augmentation}")
    print("=" * 50)
    
    # Chargement des données
    print("\n[1/4] Chargement des données...")
    train_dataset, val_dataset, test_dataset, (x_test, y_test) = get_cifar10_datasets(
        batch_size=args.batch_size
    )
    
    # Création du modèle
    print("\n[2/4] Création du modèle...")
    model = get_cnn_model(use_augmentation=args.augmentation)
    model.summary()
    
    # Compilation
    print("\n[3/4] Compilation du modèle...")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=args.learning_rate),
        loss=losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(args.save_dir, 'cnn_best.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            verbose=1
        )
    ]
    
    # Entraînement
    print("\n[4/4] Entraînement...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Évaluation finale
    print("\nÉvaluation sur le jeu de test...")
    test_loss, test_acc = model.evaluate(test_dataset, verbose=0)
    print(f"Loss : {test_loss:.4f}")
    print(f"Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Sauvegarde finale
    model.save(os.path.join(args.save_dir, 'cnn_final.keras'))
    
    # Visualisation
    plot_training_history(history, save_path="training_history_cnn.png")
    
    print("\n✅ Entraînement terminé avec succès !")
    
    return history, test_acc


if __name__ == "__main__":
    main()
