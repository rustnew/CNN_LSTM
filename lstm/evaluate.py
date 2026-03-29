"""
Script d'évaluation du modèle LSTM
"""

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import joblib

from utils.data_loader import get_lstm_datasets


def parse_args():
    parser = argparse.ArgumentParser(description="Évaluation du modèle LSTM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin du modèle sauvegardé")
    parser.add_argument("--scaler_path", type=str, help="Chemin du scaler sauvegardé")
    parser.add_argument("--batch_size", type=int, default=32, help="Taille des lots")
    parser.add_argument("--sequence_length", type=int, default=120, help="Longueur des séquences")
    parser.add_argument("--plot", action="store_true", help="Générer les graphiques")
    parser.add_argument("--save_fig", action="store_true", help="Sauvegarder les graphiques")
    return parser.parse_args()


def inverse_transform_predictions(y_pred, y_true, scaler, feature_index=0):
    """
    Inverse la normalisation pour revenir aux valeurs originales
    """
    # Créer des tableaux factices pour l'inverse transform
    dummy_pred = np.zeros((len(y_pred), scaler.scale_.shape[0]))
    dummy_true = np.zeros((len(y_true), scaler.scale_.shape[0]))
    
    dummy_pred[:, feature_index] = y_pred.flatten()
    dummy_true[:, feature_index] = y_true.flatten()
    
    y_pred_orig = scaler.inverse_transform(dummy_pred)[:, feature_index]
    y_true_orig = scaler.inverse_transform(dummy_true)[:, feature_index]
    
    return y_pred_orig, y_true_orig


def plot_predictions(y_true, y_pred, title="Prédictions vs Valeurs Réelles", save_path=None):
    """
    Affiche la superposition des prédictions et des valeurs réelles
    """
    plt.figure(figsize=(14, 6))
    
    # Afficher seulement les 500 premiers points pour la lisibilité
    n_display = min(500, len(y_true))
    
    plt.plot(y_true[:n_display], label='Valeurs Réelles', color='blue', alpha=0.7)
    plt.plot(y_pred[:n_display], label='Prédictions', color='red', alpha=0.7)
    
    plt.title(title)
    plt.xlabel('Pas de temps')
    plt.ylabel('Température (°C)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Graphique sauvegardé : {save_path}")
    
    plt.show()


def plot_error_distribution(y_true, y_pred, save_path=None):
    """
    Affiche la distribution des erreurs de prédiction
    """
    errors = y_true - y_pred
    
    plt.figure(figsize=(10, 5))
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', label='Erreur nulle')
    plt.title('Distribution des Erreurs de Prédiction')
    plt.xlabel('Erreur (°C)')
    plt.ylabel('Fréquence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    
    plt.show()


def main():
    args = parse_args()
    
    print("=" * 50)
    print("Évaluation du modèle LSTM")
    print("=" * 50)
    
    # Chargement du modèle
    print(f"\n[1/4] Chargement du modèle : {args.checkpoint}")
    model = tf.keras.models.load_model(args.checkpoint)
    model.summary()
    
    # Chargement du scaler
    print("\n[2/4] Chargement du scaler...")
    if args.scaler_path:
        scaler = joblib.load(args.scaler_path)
    else:
        # Charger depuis le dossier par défaut
        scaler = joblib.load("models/saved/scaler.pkl")
    
    # Chargement des données de test
    print("\n[3/4] Chargement des données de test...")
    _, _, test_dataset, _, (X_test, y_test) = get_lstm_datasets(
        sequence_length=args.sequence_length,
        batch_size=args.batch_size
    )
    
    # Évaluation
    print("\n[4/4] Évaluation...")
    test_loss, test_mae = model.evaluate(test_dataset, verbose=1)
    print(f"\nRésultats sur le jeu de test :")
    print(f"  - Loss (MSE) : {test_loss:.6f}")
    print(f"  - MAE : {test_mae:.6f}")
    
    # Prédictions
    print("\nGénération des prédictions...")
    y_pred_scaled = model.predict(test_dataset)
    y_pred_scaled = y_pred_scaled.flatten()
    
    # Inverse transform pour obtenir les vraies valeurs
    y_pred, y_true = inverse_transform_predictions(y_pred_scaled, y_test, scaler)
    
    # Métriques sur les vraies valeurs
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse_orig = mean_squared_error(y_true, y_pred)
    mae_orig = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\nMétriques sur les valeurs originales (température en °C) :")
    print(f"  - MSE : {mse_orig:.4f} °C²")
    print(f"  - RMSE : {np.sqrt(mse_orig):.4f} °C")
    print(f"  - MAE : {mae_orig:.4f} °C")
    print(f"  - R² Score : {r2:.4f}")
    
    # Visualisations
    if args.plot:
        print("\nGénération des graphiques...")
        
        # Graphique prédictions vs réelles
        plot_predictions(
            y_true, y_pred,
            title="Prédictions LSTM vs Valeurs Réelles (Température)",
            save_path="predictions_lstm.png" if args.save_fig else None
        )
        
        # Distribution des erreurs
        plot_error_distribution(
            y_true, y_pred,
            save_path="error_distribution_lstm.png" if args.save_fig else None
        )
    
    print("\n✅ Évaluation terminée avec succès !")


if __name__ == "__main__":
    main()
