import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import matplotlib

matplotlib.use("Agg")  # Script en ligne de commande : on sauvegarde les figures sans les afficher
import numpy as np
import typer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

from src.dataset import make_datasets
from src.model import define_model
from utils.plot import plot_confusion_matrix_simple, plot_history_simple


def main(
    batch_size: int = typer.Option(
        64, "--batch-size", "-b", min=1, help="Taille du batch"
    ),
    epochs: int = typer.Option(
        5, "--epochs", "-e", min=1, help="Nombre d'epochs"
    ),
) -> None:
    typer.echo(f"Entraînement avec batch_size={batch_size} sur {epochs} epochs")

    models_dir = root_dir / "models"
    models_dir.mkdir(exist_ok=True)

    train_ds, val_ds, test_ds, scaler = make_datasets(
        root_dir / "data", batch_size=batch_size
    )
    labels = np.unique(train_ds.y)
    input_dim = train_ds.x.shape[1]
    num_classes = len(labels)

    model = define_model(input_dim, num_classes, learning_rate=1e-3)
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
    )

    plot_history_simple(history, models_dir / "history_simple.png")
    model.save(models_dir / "mlp_simple.keras")
    joblib.dump(scaler, models_dir / "scaler.joblib")

    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest -> Loss: {loss:.4f} | Accuracy: {acc:.4f}\n")

    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_test = test_ds.y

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
    dummy.fit(train_ds.x, train_ds.y)

    acc_baseline = dummy.score(test_ds.x, y_test)
    acc_model = accuracy_score(y_test, y_pred)

    print(f"Baseline (classe majoritaire) : {acc_baseline:.2%}")
    print(f"Modèle (test)                 : {acc_model:.2%}")
    print(f"Gain                          : {(acc_model - acc_baseline) * 100:+.2f} points")


if __name__ == "__main__":
    typer.run(main)
