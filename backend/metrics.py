import matplotlib

matplotlib.use("Agg")  # draw to files only, no pop-up window (safe inside a server)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(y_true, y_pred) -> dict:
    """Macro F1 treats every class equally; accuracy is shown alongside for comparison."""
    return {
        "val_f1": float(f1_score(y_true, y_pred, average="macro")),
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def save_confusion_matrix(y_true, y_pred, class_names, path="confusion_matrix.png") -> str:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def text_report(y_true, y_pred, class_names) -> str:
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)