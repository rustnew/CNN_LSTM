"""
Script pour télécharger les jeux de données et les placer dans les dossiers `cnn/data` et `lstm/data`.

Comportement :
- CIFAR-10 : utilise `tf.keras.datasets.cifar10.load_data()` puis sauvegarde en npz
- Jena Climate : télécharge et extrait le CSV depuis l'URL officielle

Ce script nécessite TensorFlow et numpy/pandas.
"""

import os
import shutil
import numpy as np
import urllib.request
import tarfile
import zipfile
import tempfile
import pickle

def download_cifar10(target_dir):
    # Try TensorFlow first for robustness
    try:
        import tensorflow as tf
        from tensorflow.keras import datasets
        print("Téléchargement CIFAR-10 via Keras...")
        (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()
        os.makedirs(target_dir, exist_ok=True)
        out_path = os.path.join(target_dir, 'cifar10.npz')
        np.savez_compressed(out_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
        print(f"CIFAR-10 sauvegardé : {out_path}")
        return True
    except Exception:
        print("TensorFlow non disponible — utilisation du téléchargement HTTP pour CIFAR-10")

    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    try:
        with tempfile.TemporaryDirectory() as td:
            archive_path = os.path.join(td, 'cifar-10-python.tar.gz')
            print(f"Téléchargement {url} -> {archive_path}...")
            urllib.request.urlretrieve(url, archive_path)
            print("Extraction de l'archive...")
            with tarfile.open(archive_path, 'r:gz') as tar:
                tar.extractall(path=td)

            extracted = os.path.join(td, 'cifar-10-batches-py')
            # Load batches
            x_train_list = []
            y_train_list = []
            for i in range(1, 6):
                batch_file = os.path.join(extracted, f'data_batch_{i}')
                with open(batch_file, 'rb') as f:
                    batch = pickle.load(f, encoding='latin1')
                data = batch['data']  # shape (10000, 3072)
                labels = batch.get('labels') or batch.get('fine_labels') or batch.get('labels')
                x = np.reshape(data, (-1, 3, 32, 32)).transpose(0, 2, 3, 1)
                x_train_list.append(x)
                y_train_list.extend(labels)

            x_train = np.concatenate(x_train_list, axis=0)
            y_train = np.array(y_train_list, dtype=np.int64)

            # test batch
            with open(os.path.join(extracted, 'test_batch'), 'rb') as f:
                batch = pickle.load(f, encoding='latin1')
            x_test = np.reshape(batch['data'], (-1, 3, 32, 32)).transpose(0, 2, 3, 1)
            y_test = np.array(batch.get('labels'), dtype=np.int64)

            os.makedirs(target_dir, exist_ok=True)
            out_path = os.path.join(target_dir, 'cifar10.npz')
            np.savez_compressed(out_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
            print(f"CIFAR-10 sauvegardé : {out_path}")
            return True
    except Exception as e:
        print("Échec du téléchargement CIFAR-10 via HTTP :", e)
        return False


def download_jena(target_dir):
    url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
    try:
        with tempfile.TemporaryDirectory() as td:
            archive_path = os.path.join(td, 'jena_climate_2009_2016.csv.zip')
            print(f"Téléchargement {url} -> {archive_path}...")
            urllib.request.urlretrieve(url, archive_path)
            print("Extraction de l'archive...")
            with zipfile.ZipFile(archive_path, 'r') as z:
                z.extractall(td)

            # trouver le fichier csv extrait
            csv_files = [f for f in os.listdir(td) if f.endswith('.csv')]
            if not csv_files:
                # parfois extraction crée a nested folder
                for root, dirs, files in os.walk(td):
                    for f in files:
                        if f.endswith('.csv'):
                            csv_files.append(os.path.join(root, f))
            if not csv_files:
                print("Fichier CSV introuvable dans l'archive Jena.")
                return False

            csv_path = csv_files[0] if os.path.isabs(csv_files[0]) else os.path.join(td, csv_files[0])
            os.makedirs(target_dir, exist_ok=True)
            dest = os.path.join(target_dir, os.path.basename(csv_path))
            shutil.copy(csv_path, dest)
            print(f"Jena Climate sauvegardé : {dest}")
            return True
    except Exception as e:
        print("Échec du téléchargement Jena Climate :", e)
        return False


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cifar_dir = os.path.join(repo_root, 'cnn', 'data')
    jena_dir = os.path.join(repo_root, 'lstm', 'data')

    ok1 = download_cifar10(cifar_dir)
    ok2 = download_jena(jena_dir)

    if ok1 and ok2:
        print('\nTéléchargements terminés avec succès.')
    else:
        print('\nUn ou plusieurs téléchargements ont échoué. Voir messages ci-dessus.')


if __name__ == '__main__':
    main()
