import os
from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)


# 1. Load Dataset

df = pd.read_csv("data/wdbc.csv")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())


# 2. Separate X and Y

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"B": 0, "M": 1})


# 3. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# 4. Define SVM Models

models = {
    "Linear": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="linear",
            C=1
        ))
    ]),

    "RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            probability=True
        ))
    ])
}


# 5. Train and Evaluate Full-Feature SVM Models

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0)
    }

results_df = pd.DataFrame(results).T

print("\nFull-feature SVM Results:")
print(results_df.round(4))


# 6. Best Full-Feature Model

best_name = results_df["F1-score"].idxmax()
best_model = models[best_name]
best_pred = predictions[best_name]

print("\nBest Full-Feature Model:", best_name)
print("\nClassification Report:")
print(classification_report(
    y_test,
    best_pred,
    target_names=["Benign (B)", "Malignant (M)"]
))


# 7. Plot Full-Feature Model Comparison

ax = results_df.plot(
    kind="bar",
    figsize=(9, 5),
    ylim=(0.85, 1.01)
)

ax.set_title("SVM Performance Comparison - All 30 Features")
ax.set_xlabel("Kernel")
ax.set_ylabel("Score")
ax.tick_params(axis="x", rotation=0)
ax.legend(loc="lower right")

plt.tight_layout()
plt.show()


# 8. Confusion Matrix

cm = confusion_matrix(y_test, best_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign (B)", "Malignant (M)"]
)

disp.plot(values_format="d")
plt.title(f"Confusion Matrix - {best_name} SVM")
plt.tight_layout()
plt.show()


# 9. PCA Visualization

# PCA is used only for visualization.
# Fit the scaler and PCA on the full dataset here, as in the original workflow.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))

for class_value, class_name in [
    (0, "Benign (B)"),
    (1, "Malignant (M)")
]:
    mask = (y.to_numpy() == class_value)
    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=class_name,
        alpha=0.7
    )

plt.title("Breast Cancer Dataset - PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()
plt.show()


# 10. ROC Curve (RBF)

rbf_model = models["RBF"]
y_score = rbf_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_score)
auc = roc_auc_score(y_test, y_score)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"RBF SVM (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve - RBF SVM")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

print("\nROC-AUC:", round(auc, 4))


# 11. Exhaustive Two-Feature SVM Search
#
# There are 30 input features, so there are:
# 30 choose 2 = 435 unique feature pairs.
# Each pair is evaluated with both Linear and RBF kernels.
# Y (diagnosis) remains the same in every experiment.

print("\nStarting exhaustive two-feature search...")

pair_results = []

for feature_1, feature_2 in combinations(X.columns, 2):
    selected_features = [feature_1, feature_2]

    for kernel_name in ["linear", "rbf"]:
        pair_model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel=kernel_name,
                C=1,
                gamma="scale"
            ))
        ])

        pair_model.fit(X_train[selected_features], y_train)
        pair_pred = pair_model.predict(X_test[selected_features])

        pair_results.append({
            "Feature 1": feature_1,
            "Feature 2": feature_2,
            "Kernel": kernel_name,
            "Accuracy": accuracy_score(y_test, pair_pred),
            "Precision": precision_score(
                y_test, pair_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, pair_pred, zero_division=0
            ),
            "F1-score": f1_score(
                y_test, pair_pred, zero_division=0
            )
        })

pair_results_df = pd.DataFrame(pair_results)

# F1-score is the primary selection metric.
# Recall and Accuracy are used as tie-breakers.
pair_results_df = pair_results_df.sort_values(
    by=["F1-score", "Recall", "Accuracy"],
    ascending=False
).reset_index(drop=True)

os.makedirs("outputs", exist_ok=True)

pair_results_df.to_csv(
    "outputs/all_two_feature_results.csv",
    index=False
)

print("\nNumber of unique feature pairs:", len(list(combinations(X.columns, 2))))
print("Number of evaluated pair/kernel combinations:", len(pair_results_df))

print("\nTop 10 two-feature combinations:")
print(pair_results_df.head(10).to_string(index=False))

# Keep the best kernel result for each unique feature pair.
top_five_pairs_df = (
    pair_results_df
    .drop_duplicates(subset=["Feature 1", "Feature 2"], keep="first")
    .head(5)
    .reset_index(drop=True)
)
top_five_pairs_df.insert(0, "Rank", range(1, len(top_five_pairs_df) + 1))
top_five_pairs_df.to_csv("outputs/top_5_two_feature_pairs.csv", index=False)

print("\nTop 5 UNIQUE two-feature combinations:")
print(top_five_pairs_df.to_string(index=False))


# 12. Select the Best Pair Across ALL 435 Feature Pairs

best_pair_result = pair_results_df.iloc[0]

best_feature_1 = best_pair_result["Feature 1"]
best_feature_2 = best_pair_result["Feature 2"]
best_pair_kernel = best_pair_result["Kernel"]
best_pair_features = [best_feature_1, best_feature_2]

print("\nBest Two-Feature Combination (searched across all pairs):")
print("Feature 1:", best_feature_1)
print("Feature 2:", best_feature_2)
print("Kernel:", best_pair_kernel)
print("Accuracy:", round(best_pair_result["Accuracy"], 4))
print("Precision:", round(best_pair_result["Precision"], 4))
print("Recall:", round(best_pair_result["Recall"], 4))
print("F1-score:", round(best_pair_result["F1-score"], 4))


# 13. Function to Plot a 2D SVM Decision Boundary and Support Vectors

def plot_svm_pair(feature_1, feature_2, kernel, title, output_file):
    """
    Train an SVM using two selected features and plot:
    - Benign and malignant training samples
    - Decision boundary (level 0)
    - Margin boundaries (levels -1 and +1)
    - Support vectors
    """

    selected_features = [feature_1, feature_2]

    pair_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel=kernel,
            C=1,
            gamma="scale"
        ))
    ])

    pair_model.fit(X_train[selected_features], y_train)

    # Build a mesh in the original feature units.
    x_min = X_train[feature_1].min()
    x_max = X_train[feature_1].max()
    y_min = X_train[feature_2].min()
    y_max = X_train[feature_2].max()

    x_padding = (x_max - x_min) * 0.08
    y_padding = (y_max - y_min) * 0.08

    xx, yy = np.meshgrid(
        np.linspace(x_min - x_padding, x_max + x_padding, 300),
        np.linspace(y_min - y_padding, y_max + y_padding, 300)
    )

    mesh = pd.DataFrame({
        feature_1: xx.ravel(),
        feature_2: yy.ravel()
    })

    decision_values = pair_model.decision_function(mesh)
    decision_values = decision_values.reshape(xx.shape)

    plt.figure(figsize=(9, 7))

    # Decision boundary and margin contours.
    available_levels = [
        level for level in [-1, 0, 1]
        if decision_values.min() <= level <= decision_values.max()
    ]

    contour = plt.contour(
        xx,
        yy,
        decision_values,
        levels=available_levels,
        linestyles=["--" if level != 0 else "-"
                    for level in available_levels]
    )
    plt.clabel(contour, inline=True, fontsize=9)

    # Plot training samples by class.
    for class_value, class_name in [
        (0, "Benign (B)"),
        (1, "Malignant (M)")
    ]:
        mask = (y_train.to_numpy() == class_value)

        plt.scatter(
            X_train.loc[mask, feature_1],
            X_train.loc[mask, feature_2],
            label=class_name,
            alpha=0.65
        )

    # Convert support vectors from scaled units back to original units.
    fitted_scaler = pair_model.named_steps["scaler"]
    fitted_svm = pair_model.named_steps["svm"]

    support_vectors_original = fitted_scaler.inverse_transform(
        fitted_svm.support_vectors_
    )

    plt.scatter(
        support_vectors_original[:, 0],
        support_vectors_original[:, 1],
        marker="o",
        facecolors="none",
        edgecolors="black",
        s=110,
        linewidths=1.5,
        label="Support Vectors"
    )

    plt.title(
        f"{title}\n"
        f"{feature_1} vs {feature_2} | {kernel.upper()} SVM"
    )
    plt.xlabel(feature_1)
    plt.ylabel(feature_2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()


# 14. Plot Three Example Feature Combinations

# These are three illustrative pairs.
# They are NOT used to restrict the exhaustive search.
example_pairs = [
    ("radius_mean", "texture_mean"),
    ("area_mean", "smoothness_mean"),
    ("concavity_worst", "concave_points_worst")
]

print("\nPlotting three example feature combinations...")

for index, (feature_1, feature_2) in enumerate(example_pairs, start=1):
    plot_svm_pair(
        feature_1,
        feature_2,
        best_pair_kernel,
        title=f"Example Feature Pair {index}",
        output_file=f"outputs/example_pair_{index}.png"
    )


# 15. Plot the Best Combination Found Across All Feature Pairs

print("\nPlotting the best combination found in the complete search...")

plot_svm_pair(
    best_feature_1,
    best_feature_2,
    best_pair_kernel,
    title="Best Two-Feature Combination Across All 435 Pairs",
    output_file="outputs/best_two_feature_pair.png"
)

# 16. Visualize the Top 5 UNIQUE Feature Pairs in One Figure

print("\nCreating the Top 5 feature-pair visualization...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.ravel()

for rank, row in top_five_pairs_df.iterrows():
    feature_1 = row["Feature 1"]
    feature_2 = row["Feature 2"]
    kernel_name = row["Kernel"]
    ax = axes[rank]

    selected_features = [feature_1, feature_2]
    top_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel_name, C=1, gamma="scale"))
    ])
    top_model.fit(X_train[selected_features], y_train)

    x_min, x_max = X_train[feature_1].min(), X_train[feature_1].max()
    y_min, y_max = X_train[feature_2].min(), X_train[feature_2].max()
    x_pad = (x_max - x_min) * 0.08
    y_pad = (y_max - y_min) * 0.08
    xx, yy = np.meshgrid(
        np.linspace(x_min - x_pad, x_max + x_pad, 220),
        np.linspace(y_min - y_pad, y_max + y_pad, 220)
    )
    mesh = pd.DataFrame({feature_1: xx.ravel(), feature_2: yy.ravel()})
    decision = top_model.decision_function(mesh).reshape(xx.shape)
    levels = [v for v in [-1, 0, 1] if decision.min() <= v <= decision.max()]
    if levels:
        ax.contour(xx, yy, decision, levels=levels,
                   linestyles=["--" if v != 0 else "-" for v in levels])

    for class_value, class_name in [(0, "Benign (B)"), (1, "Malignant (M)")]:
        mask = (y_train.to_numpy() == class_value)
        ax.scatter(X_train.loc[mask, feature_1], X_train.loc[mask, feature_2],
                   label=class_name, alpha=0.6, s=18)

    scaler_top = top_model.named_steps["scaler"]
    svm_top = top_model.named_steps["svm"]
    support_original = scaler_top.inverse_transform(svm_top.support_vectors_)
    ax.scatter(support_original[:, 0], support_original[:, 1],
               marker="o", facecolors="none", edgecolors="black",
               s=65, linewidths=1, label="Support Vectors")
    ax.set_title(f"Top {rank + 1}: {feature_1} + {feature_2}\n"
                 f"{kernel_name.upper()} | F1={row['F1-score']:.4f}")
    ax.set_xlabel(feature_1)
    ax.set_ylabel(feature_2)

fig.delaxes(axes[5])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3)
fig.suptitle("Top 5 Unique Two-Feature SVM Combinations", fontsize=16)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.savefig("outputs/top_5_two_feature_pairs.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nPairwise search completed.")
print("Full results saved to: outputs/all_two_feature_results.csv")
print("Plots saved inside the outputs/ directory.")
