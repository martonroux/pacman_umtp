import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dataset import load_data
from model import define_model
from utils.plot import plot_confusion_matrix_simple, plot_history_simple

import typer

def main(
    batch_size: int = typer.Option(
        32, "--batch-size", "-b", min=1, help="Taille du batch"
    ),
    epochs: int = typer.Option(
        5, "--epochs", "-e", min=1, help="Nombre d'epochs"
    ),
) -> None:
    typer.echo(f"Entraînement avec batch_size={batch_size} sur {epochs} epochs")

if __name__ == "__main__":
    typer.run(main)

models_dir = root_dir / "models"
models_dir.mkdir(exist_ok=True)

X, y = load_data(root_dir / "data")
labels = np.unique(y)
input_dim = X.shape[1]
num_classes = len(labels)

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
model.save(models_dir / "mlp_simple.keras")
joblib.dump(scaler, models_dir / "scaler.joblib")

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest -> Loss: {loss:.4f} | Accuracy: {acc:.4f}\n")

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=[f"class {c}" for c in labels],
    digits=3,
    zero_division=0,
))

plot_confusion_matrix_simple(
    models_dir / "confusion_matrix.png", y_test, y_pred, labels=labels, normalize=None
)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

acc_baseline = dummy.score(X_test, y_test)
acc_model = accuracy_score(y_test, y_pred)

print(f"Baseline (classe majoritaire) : {acc_baseline:.2%}")
print(f"Modèle (test)                 : {acc_model:.2%}")
print(f"Gain                          : {(acc_model - acc_baseline) * 100:+.2f} points")
