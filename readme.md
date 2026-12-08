# Breast Cancer Classification using Support Vector Machine (SVM)

## 1. Project Overview

This project focuses on classifying breast cancer tumors as **Benign (B)** or **Malignant (M)** using the Support Vector Machine (SVM) algorithm.

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset, which contains numerical measurements extracted from digitized images of fine needle aspirates (FNA) of breast masses.

Two different SVM kernels, Linear and RBF, are implemented and compared to evaluate their classification performance.

The main objective is to investigate how effectively SVM can distinguish between benign and malignant tumors based on their geometric and statistical characteristics.

---

## 2. Dataset Description

**Dataset Name:** Breast Cancer Wisconsin (Diagnostic)

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

### Dataset Information

| Property | Description |
|---|---|
| Total Samples | 569 |
| Total Columns | 32 |
| Input Features | 30 |
| Target Variable | Diagnosis |
| Number of Classes | 2 |
| Feature Type | Numerical |
| Target Type | Categorical |
| File Format | .data |

The dataset contains 569 observations and 32 columns, including an identification column, a target column, and 30 numerical features.

### Target Variable (Y)

The target variable is `diagnosis`, which represents the tumor classification.

It contains two possible classes:

- **B (Benign):** Non-cancerous tumor.
- **M (Malignant):** Cancerous tumor.

For model training, these labels are encoded as:

| Original Label | Encoded Value |
|---|---|
| B | 0 |
| M | 1 |

### Input Features (X)

The dataset contains 30 numerical features describing the characteristics of cell nuclei.

These features are derived from 10 fundamental measurements, each calculated using three different statistical approaches:

- **Mean:** The mean value of the measurement.
- **SE (Standard Error):** The standard error of the measurement.
- **Worst:** The mean of the three largest values of the measurement.

#### A. Mean Features

| Feature | Description |
|---|---|
| radius_mean | Mean of distances from the center to points on the nucleus boundary. |
| texture_mean | Mean variation in gray-scale intensity. |
| perimeter_mean | Mean perimeter of the nucleus. |
| area_mean | Mean area of the nucleus. |
| smoothness_mean | Mean local variation in radius lengths. |
| compactness_mean | Mean compactness of the nucleus. |
| concavity_mean | Mean severity of concave portions of the contour. |
| concave_points_mean | Mean number of concave portions of the contour. |
| symmetry_mean | Mean symmetry of the nucleus. |
| fractal_dimension_mean | Mean fractal dimension of the nucleus boundary. |

#### B. Standard Error (SE) Features

| Feature | Description |
|---|---|
| radius_se | Standard error of radius. |
| texture_se | Standard error of texture. |
| perimeter_se | Standard error of perimeter. |
| area_se | Standard error of area. |
| smoothness_se | Standard error of smoothness. |
| compactness_se | Standard error of compactness. |
| concavity_se | Standard error of concavity. |
| concave_points_se | Standard error of concave points. |
| symmetry_se | Standard error of symmetry. |
| fractal_dimension_se | Standard error of fractal dimension. |

#### C. Worst Features

| Feature | Description |
|---|---|
| radius_worst | Mean of the three largest radius values. |
| texture_worst | Mean of the three largest texture values. |
| perimeter_worst | Mean of the three largest perimeter values. |
| area_worst | Mean of the three largest area values. |
| smoothness_worst | Mean of the three largest smoothness values. |
| compactness_worst | Mean of the three largest compactness values. |
| concavity_worst | Mean of the three largest concavity values. |
| concave_points_worst | Mean of the three largest concave points values. |
| symmetry_worst | Mean of the three largest symmetry values. |
| fractal_dimension_worst | Mean of the three largest fractal dimension values. |

The `id` column is excluded from model training because it is only an identification value and does not represent a meaningful predictive feature.

---

## 3. Project Objectives

The main objectives of this project are:

1. Load and explore the Breast Cancer Wisconsin dataset.
2. Separate input features (X) from the target variable (Y).
3. Encode categorical target labels into numerical values.
4. Split the dataset into training and testing sets.
5. Apply feature scaling using StandardScaler.
6. Train SVM models with different kernels.
7. Compare model performance using classification metrics.
8. Visualize classification results and feature distribution.
9. Analyze the differences between Linear and RBF kernels.

---

## 4. Methodology

### 4.1 Data Preprocessing

The dataset is loaded using Pandas.

The following preprocessing steps are performed:

- Remove the ID column.
- Separate the 30 input features from the target variable.
- Encode diagnosis labels (B = 0, M = 1).
- Split the dataset into training and testing sets.

### 4.2 Train-Test Split

The dataset is divided into two subsets:

| Dataset | Percentage | Samples |
|---|---:|---:|
| Training Set | 80% | 455 |
| Testing Set | 20% | 114 |
| Total | 100% | 569 |

The `stratify` parameter is used to preserve the class distribution in both subsets.

A random state of 42 is used to make the experiment reproducible.

### 4.3 Feature Scaling

StandardScaler is applied before training the SVM models.

This step transforms numerical features to have approximately zero mean and unit variance.

Feature scaling is particularly important for SVM because the algorithm relies on distances and margins between data points.

Scaling is implemented inside a Pipeline to ensure that the scaler is fitted only on the training data.

### 4.4 SVM Models

Two SVM configurations are implemented.

**Linear Kernel**

The Linear kernel attempts to find a linear decision boundary that separates the two classes.

Parameters:

- Kernel: Linear
- C = 1

**RBF Kernel**

The Radial Basis Function (RBF) kernel can model nonlinear relationships between features.

Parameters:

- Kernel: RBF
- C = 1
- Gamma = scale

The two models are trained using the same training and testing split to ensure a fair comparison.

---

## 5. Evaluation Metrics

The models are evaluated using four main classification metrics:

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified samples. |
| Precision | Percentage of predicted positive samples that are actually positive. |
| Recall | Percentage of actual positive samples correctly identified. |
| F1-score | Harmonic mean of Precision and Recall. |

Additionally, the following evaluation tools are used:

- Confusion Matrix
- Classification Report
- ROC Curve
- ROC-AUC Score

For this project, the positive class is Malignant (M).

---

## 6. Experimental Results

After training and testing both SVM models, the following results were obtained:

### Model Comparison

| Metric | Linear Kernel | RBF Kernel |
|---|---:|---:|
| Accuracy | 96.49% | **97.37%** |
| Precision | 100.00% | 100.00% |
| Recall | 90.48% | **92.86%** |
| F1-score | 95.00% | **96.30%** |

### Best Model

The RBF kernel achieved the highest overall performance.

Its results were:

- Accuracy: 97.37%
- Precision: 100%
- Recall: 92.86%
- F1-score: 96.30%

### RBF Confusion Matrix

The confusion matrix for the RBF model is:

| Actual / Predicted | Benign (B) | Malignant (M) |
|---|---:|---:|
| Benign (B) | 72 | 0 |
| Malignant (M) | 3 | 39 |

Out of 114 test samples:

- 72 benign samples were correctly classified.
- 39 malignant samples were correctly classified.
- 3 malignant samples were incorrectly classified as benign.
- No benign samples were incorrectly classified as malignant.

### ROC-AUC Result

The RBF model achieved a ROC-AUC score of:

**0.9947**

This indicates excellent discrimination between the two classes on the test dataset.

---

## 7. Data Visualization

Several visualizations are generated to better understand the dataset and evaluate the models.

### 7.1 SVM Performance Comparison

A bar chart is used to compare Accuracy, Precision, Recall, and F1-score for Linear and RBF kernels.

This visualization helps identify which kernel performs better across different evaluation metrics.

### 7.2 Confusion Matrix

The confusion matrix visualizes the number of correct and incorrect predictions for each class.

It provides a clearer understanding of classification errors, especially false negatives and false positives.

### 7.3 PCA Visualization

Principal Component Analysis (PCA) is used to reduce the original 30-dimensional feature space to two dimensions.

The resulting scatter plot visualizes the distribution of benign and malignant samples.

PCA is used only for visualization and does not replace the original 30 features during SVM training.

### 7.4 ROC Curve

The ROC curve illustrates the relationship between the True Positive Rate and False Positive Rate at different classification thresholds.

The AUC value provides an overall measure of the model's ability to distinguish between the two classes.

---

## 8. Results Analysis

Based on the experimental results, both SVM models achieved strong classification performance.

However, the RBF kernel performed slightly better than the Linear kernel.

### Why did RBF perform better?

The RBF kernel can capture nonlinear relationships between the input features.

Since the dataset contains multiple geometric and statistical measurements, the relationship between these features and the target class may not be completely linear.

The RBF kernel can therefore provide a more flexible decision boundary.

### Important Observations

**1. High Accuracy**

Both models achieved accuracy above 96%, indicating strong classification performance on the test set.

**2. High Precision**

Both models achieved 100% precision for the malignant class. Every sample predicted as malignant was actually malignant in this test set.

**3. Recall Difference**

The RBF kernel achieved higher recall than the Linear kernel.

This means that RBF correctly identified a larger proportion of actual malignant samples.

**4. RBF Advantage**

The RBF model achieved a higher F1-score, suggesting a better balance between precision and recall in this experiment.

**5. Classification Errors**

The RBF model incorrectly classified three malignant samples as benign. This is an important limitation because false negatives are particularly concerning in a medical classification context.

---

## 9. Conclusion

In this project, Support Vector Machine was applied to the Breast Cancer Wisconsin (Diagnostic) dataset to classify tumors into benign and malignant categories.

Two different kernels, Linear and RBF, were implemented and evaluated.

The experimental results showed that the RBF kernel achieved better overall performance, with:

- 97.37% Accuracy
- 100% Precision
- 92.86% Recall
- 96.30% F1-score
- 0.9947 ROC-AUC

The results demonstrate that SVM can effectively classify this dataset, with the RBF kernel providing a slight performance improvement over the Linear kernel.

However, these results are based on a single train-test split and should not be interpreted as evidence of clinical reliability.

This project is intended for educational and machine learning experimentation purposes, not medical diagnosis.

---

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

## 11. Installation and Usage

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Make sure the `wdbc.data` file is available in the project directory.

Then run the Jupyter Notebook or Python script.

---

## 12. Project Structure

```text
Breast-Cancer-SVM/
│
├── data/
│   └── wdbc.data
│
├── notebook.ipynb
│
├── README.md
│
└── requirements.txt
```

---

## 13. Future Improvements

Possible extensions of this project include:

- Hyperparameter tuning using GridSearchCV.
- Testing different values of C and Gamma.
- Implementing cross-validation.
- Comparing SVM with other classification algorithms.
- Evaluating additional performance metrics.
- Investigating feature importance and feature selection.

