"""
Script d'entraînement du modèle LSTM
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import losses, optimizers, callbacks

from models.lstm_model import get_lstm_model
from utils.data_loader import get_lstm_datasets
from utils.visualization import plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement du modèle LSTM")
    parser.add_argument("--epochs", type=int, default=100, help="Nombre d'époques")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille des lots")
    parser.add_argument("--sequence_length", type=int, default=120, help="Longueur des séquences")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Taux d'apprentissage")
    parser.add_argument("--lstm_units", type=str, default="64,32", help="Unités LSTM (ex: 64,32)")
    parser.add_argument("--dropout", type=float, default=0.2, help="Taux de dropout")
    parser.add_argument("--save_dir", type=str, default="models/saved", help="Dossier de sauvegarde")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Convertir lstm_units en liste d'entiers
    lstm_units = [int(x) for x in args.lstm_units.split(',')]
    
    # Créer le dossier de sauvegarde
    os.makedirs(args.save_dir, exist_ok=True)
    
    print("=" * 50)
    print("Entraînement du modèle LSTM sur séries temporelles")
    print("=" * 50)
    print(f"Paramètres :")
    print(f"  - Époques : {args.epochs}")
    print(f"  - Batch size : {args.batch_size}")
    print(f"  - Sequence length : {args.sequence_length}")
    print(f"  - Learning rate : {args.learning_rate}")
    print(f"  - LSTM units : {lstm_units}")
    print(f"  - Dropout : {args.dropout}")
    print("=" * 50)
    
    # Chargement des données
    print("\n[1/4] Chargement des données...")
    train_dataset, val_dataset, test_dataset, scaler, (X_test, y_test) = get_lstm_datasets(
        sequence_length=args.sequence_length,
        batch_size=args.batch_size
    )
    
    # Obtenir input_shape
    for X_batch, _ in train_dataset.take(1):
        input_shape = X_batch.shape[1:]
        break
    print(f"Input shape : {input_shape}")
    
    # Création du modèle
    print("\n[2/4] Création du modèle...")
    model = get_lstm_model(
        input_shape=input_shape,
        lstm_units=lstm_units,
        dropout_rate=args.dropout
    )
    model.summary()
    
    # Compilation
    print("\n[3/4] Compilation du modèle...")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=args.learning_rate),
        loss=losses.MeanSquaredError(),
        metrics=['mae']
    )
    
    # Callbacks
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(args.save_dir, 'lstm_best.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1,
            min_lr=1e-6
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
    test_loss, test_mae = model.evaluate(test_dataset, verbose=0)
    print(f"Loss (MSE) : {test_loss:.6f}")
    print(f"MAE : {test_mae:.6f}")
    
    # Sauvegarde finale
    model.save(os.path.join(args.save_dir, 'lstm_final.keras'))
    
    # Sauvegarder le scaler pour l'évaluation
    import joblib
    joblib.dump(scaler, os.path.join(args.save_dir, 'scaler.pkl'))
    
    # Visualisation
    plot_training_history(history, save_path="training_history_lstm.png")
    
    print("\n✅ Entraînement terminé avec succès !")
    
    return history, test_loss


if __name__ == "__main__":
    main()
