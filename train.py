from model import build_lstm_model
from utils import load_imdb_data

# Load data
(x_train, y_train), (x_test, y_test) = load_imdb_data()

# Build model
vocab_size = 10000
model = build_lstm_model(vocab_size)

# Train
model.fit(x_train, y_train, validation_split=0.2, epochs=3, batch_size=64)

# Evaluate
loss, acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {acc:.4f}")

# Save
model.save("sentiment_model.h5")