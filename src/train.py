from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import define_model
from dataset import load_data

def plot_history_simple(history, output_path):
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(hist["loss"], label="train")
    axes[0].plot(hist["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(hist["accuracy"], label="train")
    axes[1].plot(hist["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


root_dir = Path(__file__).resolve().parent.parent
models_dir = root_dir / "models"
models_dir.mkdir(exist_ok=True)

X, y = load_data(root_dir / "data")
input_dim = X.shape[1]
num_classes = len(np.unique(y))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = define_model(input_dim, num_classes, learning_rate=1e-3)
model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=5,
    batch_size=64,
    verbose=1,
)

plot_history_simple(history, models_dir / "history_simple.png")

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest -> Loss: {loss:.4f} | Accuracy: {acc:.4f}")

model.save(models_dir / "mlp_simple.keras")
joblib.dump(scaler, models_dir / "scaler.joblib")
