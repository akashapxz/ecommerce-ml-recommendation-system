import json
import pandas as pd

from src.data_loader import load_data
from src.preprocessing import merge_data
from src.feature_engineering import create_features
from src.models import split_data
from src.pipelines import *
from src.evaluation import *
from src.clustering import cluster_data
from src.recommender import recommend
from src.visualization import *

# ----------------------------
# Load
# ----------------------------
orders, items, products, reviews = load_data()

# ----------------------------
# Merge
# ----------------------------
df = merge_data(orders, items, products, reviews)

# ----------------------------
# Feature engineering
# ----------------------------
df = create_features(df)

# ----------------------------
# Keep only numeric
# ----------------------------
df = df.select_dtypes(include=["number"])

# ----------------------------
# Classification
# ----------------------------
df_class = df.drop("review_score", axis=1)

X_train, X_test, y_train, y_test = split_data(df_class, "is_good_review")

clf = classification_pipeline()
clf.fit(X_train, y_train)

clf_metrics, preds = evaluate_classification(clf, X_test, y_test)

plot_confusion(y_test, preds)

# ----------------------------
# Regression
# ----------------------------
X_train_r, X_test_r, y_train_r, y_test_r = split_data(df, "review_score")

reg = regression_pipeline()
reg.fit(X_train_r, y_train_r)

reg_metrics = evaluate_regression(reg, X_test_r, y_test_r)

# ----------------------------
# Model Comparison Plot
# ----------------------------
plot_model_comparison({
    "Accuracy": clf_metrics["accuracy"],
    "R2 Score": reg_metrics["r2_score"]
})

# ----------------------------
# Clustering
# ----------------------------
cluster_data_input = df.drop(["review_score", "is_good_review"], axis=1)

clusters = cluster_data(cluster_data_input)

plot_clusters(cluster_data_input, clusters)

# ----------------------------
# Recommendation
# ----------------------------
rec = recommend(cluster_data_input, 0)

# ----------------------------
# Visualization
# ----------------------------
plot_distribution(df)
plot_feature_importance(clf, X_train.columns)

# ----------------------------
# Save results
# ----------------------------
results = {
    "classification": clf_metrics,
    "regression": reg_metrics,
    "clusters": list(pd.Series(clusters).value_counts()),
    "recommendations": rec
}

with open("outputs/results.json", "w") as f:
    json.dump(results, f, indent=4)

print("Project Completed 🚀")