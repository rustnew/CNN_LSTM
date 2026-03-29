"""
Fonctions de visualisation pour le modèle LSTM
"""

import matplotlib.pyplot as plt


def plot_training_history(history, save_path=None):
    """
    Affiche les courbes d'apprentissage (loss et mae)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss (MSE)
    axes[0].plot(history.history['loss'], label='Train Loss (MSE)')
    axes[0].plot(history.history['val_loss'], label='Validation Loss (MSE)')
    axes[0].set_title('Courbes de Perte (MSE)')
    axes[0].set_xlabel('Époque')
    axes[0].set_ylabel('MSE')
    axes[0].legend()
    axes[0].grid(True)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Train MAE')
    axes[1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1].set_title('Courbes de MAE')
    axes[1].set_xlabel('Époque')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Graphique sauvegardé : {save_path}")
    
    plt.show()
