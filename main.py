# SVM for Gallstone Dataset
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)

TARGET = "Gallstone Status"
CSV_PATH = "data/gallstone.csv"   # /data/gallstone.csv


# 1. Data Loading

def load_dataset(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    df.columns = df.columns.str.strip()


    if TARGET not in df.columns:
        matches = [c for c in df.columns if c.lower().strip() == TARGET.lower().strip()]
        if matches:
            df = df.rename(columns={matches[0]: TARGET})
        else:
            raise ValueError(f"Target column '{TARGET}' not found. Columns: {list(df.columns)}")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    return df

df = load_dataset(CSV_PATH)
print("Shape:", df.shape)
print("\nColumns:\n", list(df.columns))

# 2. EDA

print("\nHead:\n", df.head())
print("\nInfo:")
print(df.info())
print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
print("\nDuplicate rows:", df.duplicated().sum())

print("\nTarget distribution:")
print(df[TARGET].value_counts(dropna=False))
print("\nTarget percentage:")
print(df[TARGET].value_counts(normalize=True, dropna=False) * 100)

plt.figure(figsize=(5, 4))
sns.countplot(data=df, x=TARGET)
plt.title("Gallstone Status Distribution")
plt.xlabel("Gallstone Status")
plt.ylabel("Count")
plt.show()

missing_pct = df.isna().mean().sort_values(ascending=False) * 100
print("\nMissing percentage:\n", missing_pct[missing_pct > 0])

if missing_pct.max() > 0:
    plt.figure(figsize=(12, 5))
    missing_pct[missing_pct > 0].plot(kind="bar")
    plt.ylabel("Missing (%)")
    plt.title("Missing Values Percentage")
    plt.show()

numeric_df = df.select_dtypes(include=[np.number])
if numeric_df.shape[1] > 1:
    plt.figure(figsize=(18, 12))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.show()


# 3. Data Preprocessing


if df[TARGET].dtype == "object":
    df[TARGET] = (
        df[TARGET].astype(str).str.lower().str.strip()
        .replace({
            "0": 0, "1": 1,
            "no": 0, "yes": 1,
            "false": 0, "true": 1,
            "without gallstone": 0, "gallstone": 1
        })
    )

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)


df = df.drop_duplicates().reset_index(drop=True)
print("\nShape after dropping duplicates:", df.shape)

# 4. Feature Selection
X = df.drop(columns=[TARGET])
y = df[TARGET]

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = [c for c in X.columns if c not in numeric_features]

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", categorical_features)

# OneHotEncoder compatibility between sklearn versions
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

transformers = []

if numeric_features:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numeric_features
    ))

if categorical_features:
    transformers.append((
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe)
        ]),
        categorical_features
    ))

preprocessor = ColumnTransformer(transformers, remainder="drop")

# Train-Test Split: 80/20 stratified
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)
print("Train target distribution:\n", y_train.value_counts(normalize=True))
print("Test target distribution:\n", y_test.value_counts(normalize=True))


q1 = X_train[numeric_features].quantile(0.25)
q3 = X_train[numeric_features].quantile(0.75)
iqr = q3 - q1
outlier_report = ((X_train[numeric_features] < (q1 - 1.5 * iqr)) |
                  (X_train[numeric_features] > (q3 + 1.5 * iqr))).sum().sort_values(ascending=False)
print("\nIQR outlier counts on train:\n", outlier_report.head(15))

# 7. & 8. SVM kernels + GridSearchCV

def make_model(kernel):
    return Pipeline([
        ("prep", preprocessor),
        ("clf", SVC(kernel=kernel, probability=True, random_state=42))
    ])

base_models = {
    "Linear SVM": make_model("linear"),
    "RBF SVM": make_model("rbf"),
    "Polynomial SVM": make_model("poly")
}

param_grids = {
    "Linear SVM": {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"]
    },
    "RBF SVM": {
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto", 0.01, 0.1, 1],
        "clf__class_weight": [None, "balanced"]
    },
    "Polynomial SVM": {
        "clf__C": [0.1, 1, 10],
        "clf__degree": [2, 3],
        "clf__gamma": ["scale", 0.01, 0.1],
        "clf__coef0": [0, 1],
        "clf__class_weight": [None, "balanced"]
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def get_scores(model, X_data):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_data)[:, 1]
    return model.decision_function(X_data)

def evaluate_model(model, X_data, y_data):
    y_pred = model.predict(X_data)
    y_score = get_scores(model, X_data)
    return {
        "accuracy": accuracy_score(y_data, y_pred),
        "precision": precision_score(y_data, y_pred, zero_division=0),
        "recall": recall_score(y_data, y_pred, zero_division=0),
        "f1": f1_score(y_data, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_data, y_score),
        "y_pred": y_pred,
        "y_score": y_score
    }

results = []
fitted_models = {}

for name, model in base_models.items():
    print(f"\nTraining {name} ...")

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        scoring="f1",          # برای نامتوازن بودن کلاس‌ها f1 مناسب است؛ می‌توانی roc_auc بگذاری
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    test_metrics = evaluate_model(best_model, X_test, y_test)

    results.append({
        "model": name,
        "cv_f1": grid.best_score_,
        **{f"test_{k}": v for k, v in test_metrics.items() if k not in ["y_pred", "y_score"]},
        "best_params": grid.best_params_
    })

    fitted_models[name] = best_model
    print("Best params:", grid.best_params_)
    print("Best CV F1:", round(grid.best_score_, 4))

comparison = pd.DataFrame(results).sort_values("cv_f1", ascending=False).reset_index(drop=True)

print("\n===== Model Comparison =====")
print(comparison[["model", "cv_f1", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]])

print("\nBest params per model:")
for _, row in comparison.iterrows():
    print(row["model"], "=>", row["best_params"])

    # 9. & 10. Model Evaluation + Comparison
    for name, model in fitted_models.items():
    print("\n=====", name, "Classification Report =====")
    print(classification_report(y_test, model.predict(X_test), zero_division=0))

# انتخاب مدل نهایی بر اساس CV F1، نه فقط Test
best_name = comparison.iloc[0]["model"]
best_model = fitted_models[best_name]

print("\nFinal selected model based on CV F1:", best_name)
print("Test Confusion Matrix:\n", confusion_matrix(y_test, best_model.predict(X_test)))
print("\nTest Classification Report:\n", classification_report(y_test, best_model.predict(X_test), zero_division=0))

# 11. Visualization


labels = ["No Gallstone", "Gallstone"]

# Confusion Matrices
fig, axes = plt.subplots(1, len(fitted_models), figsize=(5 * len(fitted_models), 4))
axes = np.ravel(axes)

for ax, (name, model) in zip(axes, fitted_models.items()):
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.show()

# ROC Curves
plt.figure(figsize=(7, 6))
for name, model in fitted_models.items():
    scores = get_scores(model, X_test)
    fpr, tpr, _ = roc_curve(y_test, scores)
    plt.plot(fpr, tpr, lw=2, label=f"{name} AUC = {auc(fpr, tpr):.3f}")

plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - SVM Kernels")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()

# Model Performance Comparison
metric_cols = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]

plt.figure(figsize=(12, 6))
comparison.set_index("model")[metric_cols].plot(kind="bar", ylim=(0, 1))
plt.title("SVM Kernel Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(["Accuracy", "Precision", "Recall", "F1", "ROC AUC"], loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ذخیره مدل نهایی
joblib.dump(best_model, "best_svm_gallstone_model.joblib")
print("\nSaved: best_svm_gallstone_model.joblib")