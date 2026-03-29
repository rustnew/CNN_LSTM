"""
Modèle LSTM pour la prédiction de séries temporelles
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


class LSTMModel(Model):
    """
    Modèle LSTM pour la prédiction T+1 d'une série temporelle
    Architecture :
    - 2 couches LSTM avec dropout
    - Couches Dense pour la régression
    """
    
    def __init__(self, lstm_units=[64, 32], dropout_rate=0.2):
        super(LSTMModel, self).__init__()
        
        self.lstm1 = layers.LSTM(
            lstm_units[0],
            return_sequences=True,
            dropout=dropout_rate,
            recurrent_dropout=dropout_rate
        )
        
        self.lstm2 = layers.LSTM(
            lstm_units[1],
            return_sequences=False,
            dropout=dropout_rate,
            recurrent_dropout=dropout_rate
        )
        
        self.dense1 = layers.Dense(16, activation='relu')
        self.dense2 = layers.Dense(1, activation='linear')
    
    def call(self, inputs, training=False):
        x = self.lstm1(inputs, training=training)
        x = self.lstm2(x, training=training)
        x = self.dense1(x)
        x = self.dense2(x)
        return x
    
    def build_model(self, input_shape):
        self.build(input_shape)
        return self


def get_lstm_model(input_shape=(120, 3), lstm_units=[64, 32], dropout_rate=0.2):
    """Fonction de création du modèle LSTM"""
    model = LSTMModel(lstm_units=lstm_units, dropout_rate=dropout_rate)
    model.build((None,) + tuple(input_shape))
    return model


if __name__ == "__main__":
    model = get_lstm_model()
    model.summary()
