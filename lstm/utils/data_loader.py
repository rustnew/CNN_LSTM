"""
Chargement et préparation des données météorologiques
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler


def load_jena_climate(data_path=None):
    """
    Charge le jeu de données climatiques de Jena
    Si data_path est None, télécharge automatiquement
    """
    if data_path is None:
        # URL du dataset Jena Climate
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
        data_path = tf.keras.utils.get_file(
            'jena_climate_2009_2016.csv.zip',
            origin=url,
            extract=True
        )
        data_path = data_path.replace('.zip', '')
    
    df = pd.read_csv(data_path)
    return df


def prepare_timeseries_data(df, features=['T (degC)', 'p (mbar)', 'rh (%)'], 
                            target='T (degC)', sequence_length=120):
    """
    Prépare les données pour le modèle LSTM
    
    Args:
        df: DataFrame pandas
        features: Liste des colonnes à utiliser
        target: Colonne cible à prédire
        sequence_length: Longueur de la fenêtre temporelle
    
    Returns:
        X, y, scaler
    """
    # Sélectionner les colonnes
    data = df[features].values
    
    # Normalisation
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Création des séquences
    X, y = [], []
    target_idx = features.index(target) if target in features else 0
    
    for i in range(len(data_scaled) - sequence_length):
        X.append(data_scaled[i:i + sequence_length])
        y.append(data_scaled[i + sequence_length, target_idx])
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y, scaler


def split_data(X, y, train_ratio=0.7, val_ratio=0.2):
    """
    Divise les données en entraînement, validation et test
    """
    n_samples = len(X)
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def create_tf_dataset(X, y, batch_size=32, shuffle=True):
    """
    Crée un dataset tf.data.Dataset
    """
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=10000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def get_lstm_datasets(sequence_length=120, batch_size=32, features=None):
    """
    Fonction principale pour obtenir les datasets LSTM
    """
    if features is None:
        features = ['T (degC)', 'p (mbar)', 'rh (%)']
    
    # Chargement
    df = load_jena_climate()
    
    # Préparation
    X, y, scaler = prepare_timeseries_data(df, features, sequence_length=sequence_length)
    
    # Split
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)
    
    # Création des datasets
    train_dataset = create_tf_dataset(X_train, y_train, batch_size, shuffle=True)
    val_dataset = create_tf_dataset(X_val, y_val, batch_size, shuffle=False)
    test_dataset = create_tf_dataset(X_test, y_test, batch_size, shuffle=False)
    
    return train_dataset, val_dataset, test_dataset, scaler, (X_test, y_test)


if __name__ == "__main__":
    train_ds, val_ds, test_ds, scaler, (X_test, y_test) = get_lstm_datasets()
    print("Datasets LSTM créés avec succès !")
