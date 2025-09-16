import tensorflow as tf
from tensorflow.keras import layers, models

def build_lstm_model(vocab_size, embed_dim=128, hidden_dim=128, maxlen=200):
    model = models.Sequential([
        layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=maxlen),
        layers.LSTM(hidden_dim, return_sequences=False),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model