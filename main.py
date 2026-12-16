# ============================================================
# BREAST CANCER CLASSIFICATION USING SUPPORT VECTOR MACHINE
# Full-Feature SVM + Exhaustive Two-Feature SVM Search
# ============================================================


# 1. IMPORT LIBRARIES

import os
from itertools import combinations

import numpy as np
import pandas as pd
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


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

DATA_PATH = "data/wdbc.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("BREAST CANCER CLASSIFICATION USING SVM")
print("=" * 65)


# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["diagnosis"])

y = df["diagnosis"].map({
    "B": 0,
    "M": 1
})

if y.isna().any():
    raise ValueError(
        "Unexpected diagnosis values. Expected only B and M."
    )

print("\nNumber of Features:", X.shape[1])

print("\nClass Distribution:")
print(y.value_counts().rename({
    0: "Benign",
    1: "Malignant"
}))


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# 6. DEFINE FULL-FEATURE SVM MODELS
# ============================================================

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


# ============================================================
# 7. TRAIN AND EVALUATE FULL-FEATURE MODELS
# ============================================================

results = {}
predictions = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    results[name] = {

        "Accuracy": accuracy_score(y_test, y_pred),

        "Precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "F1-score": f1_score(
            y_test,
            y_pred,
            zero_division=0
        )

    }


results_df = pd.DataFrame(results).T

print("\nFULL-FEATURE SVM RESULTS")
print("=" * 65)

print(results_df.round(4))


# ============================================================
# 8. BEST FULL-FEATURE MODEL
# ============================================================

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


# ============================================================
# 9. FULL-FEATURE MODEL COMPARISON CHART
# ============================================================

ax = results_df.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0.85, 1.01)
)

ax.set_title(
    "SVM Performance Comparison - All 30 Features"
)

ax.set_xlabel("SVM Kernel")
ax.set_ylabel("Score")

ax.tick_params(axis="x", rotation=0)

ax.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "model_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, best_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign (B)", "Malignant (M)"]
)

disp.plot(values_format="d")

plt.title(f"Confusion Matrix - {best_name} SVM")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 11. PCA VISUALIZATION
# ============================================================

# PCA is used for visualization only.

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 7))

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

plt.savefig(
    os.path.join(OUTPUT_DIR, "pca_visualization.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nExplained Variance Ratio:",
    pca.explained_variance_ratio_
)

print(
    "Total Explained Variance:",
    round(sum(pca.explained_variance_ratio_), 4)
)


# ============================================================
# 12. ROC CURVE - RBF MODEL
# ============================================================

rbf_model = models["RBF"]

y_score = rbf_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_score)

auc = roc_auc_score(y_test, y_score)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"RBF SVM (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title("ROC Curve - RBF SVM")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "roc_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nROC-AUC:", round(auc, 4))


# ============================================================
# 13. EXHAUSTIVE TWO-FEATURE SVM SEARCH
# ============================================================

print("\n" + "=" * 65)
print("STARTING EXHAUSTIVE TWO-FEATURE SEARCH")
print("=" * 65)

# 30 choose 2 = 435 unique feature pairs.
# Every pair is tested with Linear and RBF kernels.
# Total configurations = 435 * 2 = 870.

all_feature_pairs = list(combinations(X.columns, 2))

print("\nNumber of Features:", len(X.columns))

print("Number of Unique Pairs:", len(all_feature_pairs))

pair_results = []

for pair_index, (feature_1, feature_2) in enumerate(
    all_feature_pairs,
    start=1
):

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

        pair_model.fit(
            X_train[selected_features],
            y_train
        )

        pair_pred = pair_model.predict(
            X_test[selected_features]
        )

        pair_results.append({

            "Feature 1": feature_1,

            "Feature 2": feature_2,

            "Kernel": kernel_name,

            "Accuracy": accuracy_score(
                y_test,
                pair_pred
            ),

            "Precision": precision_score(
                y_test,
                pair_pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_test,
                pair_pred,
                zero_division=0
            ),

            "F1-score": f1_score(
                y_test,
                pair_pred,
                zero_division=0
            )

        })

    if pair_index % 50 == 0:

        print(
            f"Processed {pair_index}/{len(all_feature_pairs)} pairs..."
        )


# Convert results to DataFrame

pair_results_df = pd.DataFrame(pair_results)


# Sort by F1-score, Recall, and Accuracy

pair_results_df = pair_results_df.sort_values(

    by=[
        "F1-score",
        "Recall",
        "Accuracy"
    ],

    ascending=False

).reset_index(drop=True)


# Save all results

pair_results_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "all_two_feature_results.csv"
    ),

    index=False

)


print("\nTotal Evaluated Configurations:", len(pair_results_df))


# ============================================================
# 14. TOP 10 CONFIGURATIONS
# ============================================================

print("\n" + "=" * 65)
print("TOP 10 TWO-FEATURE CONFIGURATIONS")
print("=" * 65)

print(
    pair_results_df.head(10).to_string(index=False)
)


# ============================================================
# 15. TOP 5 UNIQUE FEATURE PAIRS
# ============================================================

# Each feature pair must appear only once.
# Its best-performing kernel is retained.

top_five_pairs_df = (

    pair_results_df

    .drop_duplicates(
        subset=["Feature 1", "Feature 2"],
        keep="first"
    )

    .head(5)

    .reset_index(drop=True)

)

top_five_pairs_df.insert(
    0,
    "Rank",
    range(1, len(top_five_pairs_df) + 1)
)


# Save Top 5 table

top_five_pairs_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "top_5_two_feature_pairs.csv"
    ),

    index=False

)


print("\n" + "=" * 65)
print("TOP 5 UNIQUE TWO-FEATURE COMBINATIONS")
print("=" * 65)

print(
    top_five_pairs_df.to_string(index=False)
)


# ============================================================
# 16. BEST TWO-FEATURE COMBINATION
# ============================================================

best_pair_result = pair_results_df.iloc[0]

best_feature_1 = best_pair_result["Feature 1"]

best_feature_2 = best_pair_result["Feature 2"]

best_pair_kernel = best_pair_result["Kernel"]

best_pair_features = [
    best_feature_1,
    best_feature_2
]


print("\n" + "=" * 65)
print("BEST TWO-FEATURE COMBINATION")
print("=" * 65)

print("Feature 1:", best_feature_1)

print("Feature 2:", best_feature_2)

print("Kernel:", best_pair_kernel.upper())

print(
    "Accuracy:",
    f"{best_pair_result['Accuracy']:.4f}"
)

print(
    "Precision:",
    f"{best_pair_result['Precision']:.4f}"
)

print(
    "Recall:",
    f"{best_pair_result['Recall']:.4f}"
)

print(
    "F1-score:",
    f"{best_pair_result['F1-score']:.4f}"
)


# ============================================================
# 17. FUNCTION TO PLOT TWO-FEATURE SVM
# ============================================================

# IMPORTANT:
# This function is defined BEFORE any plotting function calls.

def plot_svm_pair(
    feature_1,
    feature_2,
    kernel,
    title,
    output_file,
    show_plot=True
):

    """
    Train an SVM using two features and visualize:

    - Benign samples
    - Malignant samples
    - Decision boundary
    - Margin boundaries
    - Support vectors
    """

    selected_features = [
        feature_1,
        feature_2
    ]

    pair_model = Pipeline([

        ("scaler", StandardScaler()),

        ("svm", SVC(
            kernel=kernel,
            C=1,
            gamma="scale"
        ))

    ])

    pair_model.fit(
        X_train[selected_features],
        y_train
    )


    # Create mesh grid

    x_min = X_train[feature_1].min()

    x_max = X_train[feature_1].max()

    y_min = X_train[feature_2].min()

    y_max = X_train[feature_2].max()

    x_padding = (x_max - x_min) * 0.08

    y_padding = (y_max - y_min) * 0.08

    xx, yy = np.meshgrid(

        np.linspace(
            x_min - x_padding,
            x_max + x_padding,
            250
        ),

        np.linspace(
            y_min - y_padding,
            y_max + y_padding,
            250
        )

    )


    # Prepare mesh data

    mesh = pd.DataFrame({

        feature_1: xx.ravel(),

        feature_2: yy.ravel()

    })


    # Calculate decision function

    decision_values = pair_model.decision_function(mesh)

    decision_values = decision_values.reshape(xx.shape)


    # Create figure

    plt.figure(figsize=(9, 7))


    # Plot decision boundary and margins

    available_levels = [

        level

        for level in [-1, 0, 1]

        if (
            decision_values.min()
            <= level
            <= decision_values.max()
        )

    ]

    if available_levels:

        contour = plt.contour(

            xx,
            yy,
            decision_values,

            levels=available_levels,

            linestyles=[

                "--" if level != 0 else "-"

                for level in available_levels

            ]

        )

        plt.clabel(
            contour,
            inline=True,
            fontsize=9
        )


    # Plot training samples

    for class_value, class_name in [

        (0, "Benign (B)"),

        (1, "Malignant (M)")

    ]:

        mask = (
            y_train.to_numpy() == class_value
        )

        plt.scatter(

            X_train.loc[mask, feature_1],

            X_train.loc[mask, feature_2],

            label=class_name,

            alpha=0.65,

            s=35

        )


    # Get support vectors

    fitted_scaler = pair_model.named_steps["scaler"]

    fitted_svm = pair_model.named_steps["svm"]


    # Convert support vectors to original feature units

    support_vectors_original = fitted_scaler.inverse_transform(

        fitted_svm.support_vectors_

    )


    # Highlight support vectors

    plt.scatter(

        support_vectors_original[:, 0],

        support_vectors_original[:, 1],

        marker="o",

        facecolors="none",

        edgecolors="black",

        s=120,

        linewidths=1.5,

        label="Support Vectors"

    )


    # Labels and title

    plt.title(

        f"{title}\n"
        f"{feature_1} vs {feature_2} | "
        f"{kernel.upper()} SVM"

    )

    plt.xlabel(feature_1)

    plt.ylabel(feature_2)

    plt.legend()

    plt.tight_layout()


    # Save image

    plt.savefig(

        output_file,

        dpi=300,

        bbox_inches="tight"

    )

    if show_plot:

        plt.show()

    else:

        plt.close()


    print("Saved:", output_file)


# ============================================================
# 18. THREE EXAMPLE FEATURE COMBINATIONS
# ============================================================

example_pairs = [

    ("radius_mean", "texture_mean"),

    ("area_mean", "smoothness_mean"),

    ("concavity_worst", "concave_points_worst")

]


print("\n" + "=" * 65)
print("PLOTTING THREE EXAMPLE FEATURE COMBINATIONS")
print("=" * 65)


for index, (feature_1, feature_2) in enumerate(

    example_pairs,

    start=1

):

    plot_svm_pair(

        feature_1,

        feature_2,

        best_pair_kernel,

        title=f"Example Feature Pair {index}",

        output_file=os.path.join(

            OUTPUT_DIR,

            f"example_pair_{index}.png"

        )

    )


# ============================================================
# 19. PLOT THE BEST TWO-FEATURE COMBINATION
# ============================================================

print("\n" + "=" * 65)
print("PLOTTING THE BEST TWO-FEATURE COMBINATION")
print("=" * 65)


plot_svm_pair(

    best_feature_1,

    best_feature_2,

    best_pair_kernel,

    title="Best Two-Feature Combination Across All Pairs",

    output_file=os.path.join(

        OUTPUT_DIR,

        "best_two_feature_pair.png"

    )

)


# ============================================================
# 20. PLOT TOP 5 UNIQUE FEATURE PAIRS
# ============================================================

print("\n" + "=" * 65)
print("CREATING TOP 5 FEATURE-PAIR VISUALIZATION")
print("=" * 65)


fig, axes = plt.subplots(

    2,

    3,

    figsize=(19, 12)

)

axes = axes.ravel()


for rank, row in top_five_pairs_df.iterrows():

    feature_1 = row["Feature 1"]

    feature_2 = row["Feature 2"]

    kernel_name = row["Kernel"]

    ax = axes[rank]


    selected_features = [
        feature_1,
        feature_2
    ]


    # Train model for this pair

    top_model = Pipeline([

        ("scaler", StandardScaler()),

        ("svm", SVC(

            kernel=kernel_name,

            C=1,

            gamma="scale"

        ))

    ])


    top_model.fit(

        X_train[selected_features],

        y_train

    )


    # Mesh grid

    x_min = X_train[feature_1].min()

    x_max = X_train[feature_1].max()

    y_min = X_train[feature_2].min()

    y_max = X_train[feature_2].max()

    x_pad = (x_max - x_min) * 0.08

    y_pad = (y_max - y_min) * 0.08


    xx, yy = np.meshgrid(

        np.linspace(
            x_min - x_pad,
            x_max + x_pad,
            200
        ),

        np.linspace(
            y_min - y_pad,
            y_max + y_pad,
            200
        )

    )


    mesh = pd.DataFrame({

        feature_1: xx.ravel(),

        feature_2: yy.ravel()

    })


    # Decision function

    decision = top_model.decision_function(mesh)

    decision = decision.reshape(xx.shape)


    levels = [

        value

        for value in [-1, 0, 1]

        if (
            decision.min()
            <= value
            <= decision.max()
        )

    ]


    if levels:

        ax.contour(

            xx,

            yy,

            decision,

            levels=levels,

            linestyles=[

                "--" if value != 0 else "-"

                for value in levels

            ]

        )


    # Plot classes

    for class_value, class_name in [

        (0, "Benign (B)"),

        (1, "Malignant (M)")

    ]:

        mask = (
            y_train.to_numpy() == class_value
        )

        ax.scatter(

            X_train.loc[mask, feature_1],

            X_train.loc[mask, feature_2],

            label=class_name,

            alpha=0.6,

            s=18

        )


    # Support vectors

    scaler_top = top_model.named_steps["scaler"]

    svm_top = top_model.named_steps["svm"]


    support_original = scaler_top.inverse_transform(

        svm_top.support_vectors_

    )


    ax.scatter(

        support_original[:, 0],

        support_original[:, 1],

        marker="o",

        facecolors="none",

        edgecolors="black",

        s=65,

        linewidths=1,

        label="Support Vectors"

    )


    # Titles

    ax.set_title(

        f"Top {rank + 1}: "
        f"{feature_1} + {feature_2}\n"
        f"{kernel_name.upper()} | "
        f"F1 = {row['F1-score']:.4f}"

    )

    ax.set_xlabel(feature_1)

    ax.set_ylabel(feature_2)


# Remove unused sixth subplot

fig.delaxes(axes[5])


# Shared legend

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(

    handles,

    labels,

    loc="lower center",

    ncol=3

)


fig.suptitle(

    "Top 5 Unique Two-Feature SVM Combinations",

    fontsize=16

)


plt.tight_layout(

    rect=[0, 0.06, 1, 0.95]

)


# Save Top 5 visualization

top5_image_path = os.path.join(

    OUTPUT_DIR,

    "top_5_two_feature_pairs.png"

)


plt.savefig(

    top5_image_path,

    dpi=300,

    bbox_inches="tight"

)

plt.show()


# ============================================================
# 21. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)

print("PROJECT COMPLETED SUCCESSFULLY")

print("=" * 65)


print("\nFULL-FEATURE BEST MODEL:")

print("Model:", best_name)

print(
    "F1-score:",
    round(results_df.loc[best_name, "F1-score"], 4)
)


print("\nBEST TWO-FEATURE MODEL:")

print("Feature 1:", best_feature_1)

print("Feature 2:", best_feature_2)

print("Kernel:", best_pair_kernel.upper())

print(
    "Accuracy:",
    round(best_pair_result["Accuracy"], 4)
)

print(
    "Precision:",
    round(best_pair_result["Precision"], 4)
)

print(
    "Recall:",
    round(best_pair_result["Recall"], 4)
)

print(
    "F1-score:",
    round(best_pair_result["F1-score"], 4)
)


print("\nTOP 5 FEATURE PAIRS:")

print(

    top_five_pairs_df[

        [
            "Rank",
            "Feature 1",
            "Feature 2",
            "Kernel",
            "F1-score"
        ]

    ].to_string(index=False)

)


print("\nOUTPUT FILES:")

print("- outputs/model_comparison.png")

print("- outputs/confusion_matrix.png")

print("- outputs/pca_visualization.png")

print("- outputs/roc_curve.png")

print("- outputs/all_two_feature_results.csv")

print("- outputs/top_5_two_feature_pairs.csv")

print("- outputs/example_pair_1.png")

print("- outputs/example_pair_2.png")

print("- outputs/example_pair_3.png")

print("- outputs/best_two_feature_pair.png")

print("- outputs/top_5_two_feature_pairs.png")


print("\nAll tasks finished!")