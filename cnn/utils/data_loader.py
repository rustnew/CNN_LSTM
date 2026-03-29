"""
Chargement et préparation des données CIFAR-10
Utilisation de tf.data.Dataset pour un pipeline performant
"""

import tensorflow as tf
from tensorflow.keras import datasets


def load_cifar10():
    """
    Charge le jeu de données CIFAR-10
    Returns:
        (x_train, y_train), (x_test, y_test) : Données brutes
    """
    (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
    
    # Convertir les labels en 1D (pour SparseCategoricalCrossentropy)
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    
    print(f"Données chargées :")
    print(f"  - Entraînement : {x_train.shape}, labels : {y_train.shape}")
    print(f"  - Test : {x_test.shape}, labels : {y_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)


def normalize_images(x_train, x_test):
    """
    Normalise les pixels entre 0 et 1
    """
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    return x_train, x_test


def create_tf_dataset(x, y, batch_size=64, shuffle=True, augment=False):
    """
    Crée un dataset tf.data.Dataset pour l'entraînement
    
    Args:
        x: Images
        y: Labels
        batch_size: Taille des lots
        shuffle: Mélanger les données
        augment: Activer l'augmentation (pipelines séparés)
    
    Returns:
        tf.data.Dataset
    """
    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=10000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def get_cifar10_datasets(batch_size=64, augment=False):
    """
    Fonction principale pour obtenir les datasets prêts pour l'entraînement
    """
    # Chargement
    (x_train, y_train), (x_test, y_test) = load_cifar10()
    
    # Normalisation
    x_train, x_test = normalize_images(x_train, x_test)
    
    # Pour la validation (20% de l'entraînement)
    val_size = int(0.2 * len(x_train))
    x_val = x_train[-val_size:]
    y_val = y_train[-val_size:]
    x_train = x_train[:-val_size]
    y_train = y_train[:-val_size]

    # Création des datasets
    train_dataset = create_tf_dataset(x_train, y_train, batch_size, shuffle=True)
    val_dataset = create_tf_dataset(x_val, y_val, batch_size, shuffle=False)
    test_dataset = create_tf_dataset(x_test, y_test, batch_size, shuffle=False)
    
    return train_dataset, val_dataset, test_dataset, (x_test, y_test)


if __name__ == "__main__":
    train_ds, val_ds, test_ds, (x_test, y_test) = get_cifar10_datasets()
    print("Datasets créés avec succès !")
