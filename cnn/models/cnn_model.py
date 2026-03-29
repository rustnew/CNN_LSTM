"""
Modèle CNN pour la classification d'images CIFAR-10
Utilisation de l'API Subclassing de Keras
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


class CustomCNN(Model):
    """
    Réseau de neurones convolutif personnalisé pour CIFAR-10
    Architecture :
    - 3 blocs Conv2D + MaxPooling2D
    - Data Augmentation intégrée
    - Classificateur Dense avec Dropout
    """
    
    def __init__(self, num_classes=10, use_augmentation=True):
        super(CustomCNN, self).__init__()
        
        self.use_augmentation = use_augmentation
        
        # Couches de Data Augmentation
        if use_augmentation:
            self.random_flip = layers.RandomFlip("horizontal")
            self.random_rotation = layers.RandomRotation(0.1)
        else:
            self.random_flip = None
            self.random_rotation = None
        
        # Premier bloc convolutionnel
        self.conv1 = layers.Conv2D(32, (3, 3), padding='same', activation='relu')
        self.pool1 = layers.MaxPooling2D((2, 2))
        
        # Deuxième bloc convolutionnel
        self.conv2 = layers.Conv2D(64, (3, 3), padding='same', activation='relu')
        self.pool2 = layers.MaxPooling2D((2, 2))
        
        # Troisième bloc convolutionnel
        self.conv3 = layers.Conv2D(128, (3, 3), padding='same', activation='relu')
        self.pool3 = layers.MaxPooling2D((2, 2))
        
        # Classificateur
        self.flatten = layers.Flatten()
        self.dense1 = layers.Dense(128, activation='relu')
        self.dropout = layers.Dropout(0.5)
        self.dense2 = layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        x = inputs
        
        # Data Augmentation (uniquement pendant l'entraînement)
        if training and self.use_augmentation:
            x = self.random_flip(x)
            x = self.random_rotation(x)
        
        # Blocs convolutionnels
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.pool3(x)
        
        # Classificateur
        x = self.flatten(x)
        x = self.dense1(x)
        
        if training:
            x = self.dropout(x)
        
        x = self.dense2(x)
        
        return x
    
    def build_model(self, input_shape=(32, 32, 3)):
        """Construit le modèle avec une forme d'entrée donnée"""
        self.build(input_shape)
        return self


def get_cnn_model(input_shape=(32, 32, 3), num_classes=10, use_augmentation=True):
    """Fonction de création du modèle CNN"""
    model = CustomCNN(num_classes=num_classes, use_augmentation=use_augmentation)
    # build expects a tuple including batch size or not; use build((None,)+input_shape) for clarity
    model.build((None,) + input_shape)
    return model


# Pour afficher le résumé du modèle
if __name__ == "__main__":
    model = get_cnn_model()
    model.summary()
