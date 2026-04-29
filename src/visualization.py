import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

os.makedirs("outputs/plots", exist_ok=True)


# ----------------------------
# 1. Confusion Matrix
# ----------------------------
def plot_confusion(y_test, preds):
    ConfusionMatrixDisplay.from_predictions(y_test, preds)
    plt.title("Confusion Matrix")
    plt.savefig("outputs/plots/confusion.png", dpi=300)
    plt.close()


# ----------------------------
# 2. Distribution
# ----------------------------
def plot_distribution(df):
    plt.figure()
    df["review_score"].hist()
    plt.title("Review Score Distribution")
    plt.savefig("outputs/plots/distribution.png", dpi=300)
    plt.close()


# ----------------------------
# 3. Feature Importance (NEW 🔥)
# ----------------------------
def plot_feature_importance(model, feature_names):
    # model is inside pipeline
    model = model.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_

        indices = np.argsort(importances)[-10:]  # top 10 features

        plt.figure()
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.title("Top Feature Importance")

        plt.savefig("outputs/plots/feature_importance.png", dpi=300)
        plt.close()


# ----------------------------
# 4. Model Comparison (NEW 🔥)
# ----------------------------
def plot_model_comparison(results):
    names = list(results.keys())
    values = list(results.values())

    plt.figure()
    plt.bar(names, values)
    plt.title("Model Performance Comparison")
    plt.xticks(rotation=20)

    plt.savefig("outputs/plots/model_comparison.png", dpi=300)
    plt.close()


# ----------------------------
# 5. Clustering Plot (NEW 🔥)
# ----------------------------
def plot_clusters(X, clusters):
    plt.figure()

    # Only plot first 2 features for visualization
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=clusters)

    plt.title("Clustering Visualization")

    plt.savefig("outputs/plots/clusters.png", dpi=300)
    plt.close()