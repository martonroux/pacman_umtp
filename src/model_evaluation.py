import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from pathlib import Path
import joblib
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.dummy import DummyClassifier
from dataset import load_data


def plot_confusion_matrix_simple(output_path, y_true, y_pred, labels=(0,1),
                                 normalize=None, title="Confusion matrix"):

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
      title=title if normalize is None else f"{title} (normalized: {normalize})"
    )

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt,
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

root_dir = Path(__file__).resolve().parent.parent
models_dir = root_dir / "models"
model = load_model(models_dir / "mlp_simple.keras")
scaler = joblib.load(models_dir / "scaler.joblib")
X, y = load_data(root_dir / "data")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_test = scaler.transform(X_test)

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

labels = np.unique(y)
target_names = [f"class {c}" for c in labels]

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=target_names,
    digits=3,
    zero_division=0,
))

plot_confusion_matrix_simple(models_dir/"confusion_matrix.png",y_test, y_pred, labels=labels, normalize=None)

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)

acc_baseline = dummy.score(X_test, y_test)
acc_model = accuracy_score(y_test, y_pred)

print(f"Baseline (classe majoritaire) : {acc_baseline:.2%}")
print(f"Modèle (test)                 : {acc_model:.2%}")
print(f"Gain                          : {(acc_model - acc_baseline) * 100:+.2f} points")
