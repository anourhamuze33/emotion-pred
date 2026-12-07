from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def evaluate_predictions(y_true, y_pred, model_name=None):
    metrics = calculate_metrics(y_true, y_pred)

    print(f"\nevaluation : {model_name}")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print(classification_report(y_true, y_pred, labels=list(range(6)), target_names=EMOTIONS, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"Matrice de confusion - {model_name}")
    plt.xlabel("emotion predite")
    plt.ylabel("emotion reelle")
    plt.savefig(f"reports/figures/confusion_matrix_{model_name.lower().replace(' ', '_')}.png", dpi=300, bbox_inches="tight")
    plt.close()
    return {**metrics, "confusion_matrix": cm, "predictions": y_pred}


def plot_training_history(history, model_name):

    epochs = range(1, len(history.history["loss"]) + 1)
    for metric, title, ylabel in [
        ("loss", "Loss", "Loss"), ("accuracy", "Accuracy", "Accuracy")
    ]:
        plt.figure()
        plt.plot(epochs, history.history[metric], label="Train")
        plt.plot(epochs, history.history[f"val_{metric}"], label="Validation")
        plt.title(f"{model_name} - {title}")
        plt.xlabel("epochs")
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True)
        plt.savefig(f"reports/figures/{model_name.lower()}_{metric}.png", dpi=300, bbox_inches="tight")
        plt.close()
