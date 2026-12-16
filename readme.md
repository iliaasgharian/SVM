# Breast Cancer Classification using Support Vector Machine (SVM)

## 1. Project Overview

This project focuses on classifying breast cancer tumors as **Benign (B)** or **Malignant (M)** using the Support Vector Machine (SVM) algorithm.

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset, which contains numerical measurements extracted from digitized images of fine needle aspirates (FNA) of breast masses.

Two different SVM kernels, **Linear** and **RBF**, are implemented and compared to evaluate their classification performance.

The main objective is to investigate how effectively SVM can distinguish between benign and malignant tumors based on the geometric and statistical characteristics of cell nuclei.

---

## 2. Dataset Description

**Dataset Name:** Breast Cancer Wisconsin (Diagnostic)  
**Original Source:** UCI Machine Learning Repository  
**Original Dataset Link:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic  
**Project Dataset File:** `data/wdbc.csv`

### 2.1 Dataset Information

| Property | Description |
|---|---|
| Total Samples | 569 |
| Total Columns in Project CSV | 31 |
| Input Features | 30 |
| Target Variable | `diagnosis` |
| Number of Classes | 2 |
| Feature Type | Numerical |
| Target Type | Categorical |
| File Format | CSV |

The original UCI file includes an identification column in addition to the diagnosis and 30 numerical features. The CSV used in this project excludes the ID column because it is only an identifier and is not used as a predictive feature. Therefore, the project CSV contains 31 columns: one target column and 30 input features.

### 2.2 Target Variable (Y)

The target variable is `diagnosis`, which represents the tumor classification.

It contains two possible classes:

- **B (Benign):** A non-cancerous tumor.
- **M (Malignant):** A cancerous tumor.

For model training, the labels are converted into numerical values:

| Original Label | Encoded Value |
|---|---:|
| B | 0 |
| M | 1 |

In this project, **Malignant (M)** is treated as the positive class when calculating Precision, Recall, and F1-score.

### 2.3 Input Features (X)

The dataset contains 30 numerical features describing the characteristics of cell nuclei.

These features are derived from 10 fundamental measurements. Each measurement is represented using three statistical forms:

- **Mean:** The average value of the measurement.
- **SE (Standard Error):** The standard error of the measurement.
- **Worst:** The mean of the three largest values of the measurement.

Together, these forms provide information about the average characteristics, variability, and largest observed measurements of the cell nuclei.

#### A. Mean Features

| Feature | Description |
|---|---|
| `radius_mean` | Mean of distances from the center to points on the nucleus boundary. |
| `texture_mean` | Mean variation in gray-scale intensity. |
| `perimeter_mean` | Mean perimeter of the nucleus. |
| `area_mean` | Mean area of the nucleus. |
| `smoothness_mean` | Mean local variation in radius lengths. |
| `compactness_mean` | Mean compactness of the nucleus. |
| `concavity_mean` | Mean severity of concave portions of the contour. |
| `concave_points_mean` | Mean number of concave portions of the contour. |
| `symmetry_mean` | Mean symmetry of the nucleus. |
| `fractal_dimension_mean` | Mean fractal dimension of the nucleus boundary. |

#### B. Standard Error (SE) Features

| Feature | Description |
|---|---|
| `radius_se` | Standard error of radius. |
| `texture_se` | Standard error of texture. |
| `perimeter_se` | Standard error of perimeter. |
| `area_se` | Standard error of area. |
| `smoothness_se` | Standard error of smoothness. |
| `compactness_se` | Standard error of compactness. |
| `concavity_se` | Standard error of concavity. |
| `concave_points_se` | Standard error of concave points. |
| `symmetry_se` | Standard error of symmetry. |
| `fractal_dimension_se` | Standard error of fractal dimension. |

#### C. Worst Features

| Feature | Description |
|---|---|
| `radius_worst` | Mean of the three largest radius values. |
| `texture_worst` | Mean of the three largest texture values. |
| `perimeter_worst` | Mean of the three largest perimeter values. |
| `area_worst` | Mean of the three largest area values. |
| `smoothness_worst` | Mean of the three largest smoothness values. |
| `compactness_worst` | Mean of the three largest compactness values. |
| `concavity_worst` | Mean of the three largest concavity values. |
| `concave_points_worst` | Mean of the three largest concave points values. |
| `symmetry_worst` | Mean of the three largest symmetry values. |
| `fractal_dimension_worst` | Mean of the three largest fractal dimension values. |

---

## 3. Project Objectives

The main objectives of this project are:

1. Load and explore the Breast Cancer Wisconsin dataset from a CSV file.
2. Understand the dataset columns and the meaning of its 30 numerical features.
3. Separate input features (X) from the target variable (Y).
4. Convert categorical diagnosis labels into numerical values.
5. Divide the dataset into training and testing sets.
6. Apply feature scaling using `StandardScaler`.
7. Train SVM models with different kernels.
8. Compare model performance using classification metrics.
9. Visualize model performance and the distribution of samples.
10. Analyze the differences between Linear and RBF kernels.

---

## 4. Methodology

### 4.1 Loading the Dataset

The dataset is loaded from `data/wdbc.csv` using the Pandas library.

```python
df = pd.read_csv("data/wdbc.csv")
```

Pandas is used because it provides convenient tools for reading CSV files, inspecting columns, selecting features, and preparing data for machine learning.

### 4.2 Separating X and Y

The dataset is divided into two parts:

- **X (Input Features):** The 30 numerical measurements used by the model to make a prediction.
- **Y (Target Variable):** The actual diagnosis that the model is supposed to predict.

```python
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"B": 0, "M": 1})
```

The `diagnosis` column is removed from X because it is the answer the model is expected to learn to predict. It is stored separately in y.

The mapping converts the text labels into numerical labels:

- `B` becomes `0`.
- `M` becomes `1`.

The model learns patterns that connect the measurements in X to the diagnosis in y.

### 4.3 Train-Test Split

The dataset is divided into two subsets:

| Dataset | Percentage | Samples |
|---|---:|---:|
| Training Set | 80% | 455 |
| Testing Set | 20% | 114 |
| Total | 100% | 569 |

The training set is used to teach the model. The testing set is kept separate and is used to evaluate how well the trained model predicts samples it did not use during training.

The `stratify=y` parameter preserves approximately the same class distribution in both subsets. A `random_state` value of 42 is used so that the split can be reproduced.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### 4.4 Feature Scaling

`StandardScaler` is applied before the SVM models.

The features have different units and numerical ranges. For example, area values can be much larger than smoothness values. Without scaling, features with larger numerical ranges may have an excessive influence on the SVM decision boundary.

StandardScaler transforms each feature so that it has approximately:

- Mean = 0
- Standard deviation = 1

Scaling is implemented inside a `Pipeline`. This is important because the scaler is fitted using the training data only, then applied to the test data. This prevents information from the test set from leaking into the training process.

### 4.5 SVM Models

Two SVM configurations are implemented and compared.

#### Linear Kernel

The Linear kernel attempts to find a linear decision boundary that separates the two classes.

Parameters:

- Kernel: `linear`
- C = `1`

The parameter C controls the trade-off between a wider decision margin and classification errors on the training data.

#### RBF Kernel

The Radial Basis Function (RBF) kernel can model nonlinear relationships between features.

Parameters:

- Kernel: `rbf`
- C = `1`
- Gamma = `scale`

The RBF kernel can create a more flexible decision boundary than the Linear kernel. The `gamma="scale"` setting lets scikit-learn calculate a gamma value based on the training data.

Both models use the same train-test split so their results can be compared fairly.

---

## 5. Evaluation Metrics

The models are evaluated using four main classification metrics.

| Metric | Description |
|---|---|
| Accuracy | The percentage of all samples that were classified correctly. |
| Precision | Of all samples predicted as malignant, the percentage that were actually malignant. |
| Recall | Of all actual malignant samples, the percentage correctly identified by the model. |
| F1-score | The harmonic mean of Precision and Recall. |

### 5.1 Why These Metrics Matter

- **Accuracy** gives an overall view of correct predictions.
- **Precision** measures how reliable the model's malignant predictions are.
- **Recall** measures how many actual malignant samples the model successfully identifies.
- **F1-score** combines Precision and Recall into a single measure.

Because the positive class is Malignant (M), a false negative occurs when an actually malignant sample is predicted as benign. This type of error is important to examine in this dataset.

### 5.2 Additional Evaluation Tools

The project also uses:

- **Confusion Matrix:** Shows correct and incorrect predictions for each class.
- **Classification Report:** Provides Precision, Recall, F1-score, and support for each class.
- **ROC Curve:** Shows the relationship between the True Positive Rate and False Positive Rate at different thresholds.
- **ROC-AUC Score:** Summarizes how well the model separates the two classes across thresholds.

---

## 6. Experimental Results

After training and testing both SVM models with the same data split, the following results were obtained.

### 6.1 Model Comparison

| Metric | Linear Kernel | RBF Kernel |
|---|---:|---:|
| Accuracy | 96.49% | **97.37%** |
| Precision | 100.00% | 100.00% |
| Recall | 90.48% | **92.86%** |
| F1-score | 95.00% | **96.30%** |

### 6.2 Best Model

The RBF kernel achieved the highest F1-score and the highest accuracy in this experiment.

Its results were:

- Accuracy: **97.37%**
- Precision: **100.00%**
- Recall: **92.86%**
- F1-score: **96.30%**
- ROC-AUC: **0.9947**

### 6.3 RBF Confusion Matrix

The confusion matrix for the RBF model is:

| Actual / Predicted | Benign (B) | Malignant (M) |
|---|---:|---:|
| Benign (B) | 72 | 0 |
| Malignant (M) | 3 | 39 |

Out of 114 test samples:

- 72 benign samples were correctly classified as benign.
- 39 malignant samples were correctly classified as malignant.
- 3 malignant samples were incorrectly classified as benign.
- 0 benign samples were incorrectly classified as malignant.

The matrix shows that the model correctly classified 111 out of 114 test samples.

### 6.4 Linear Confusion Matrix

The confusion matrix for the Linear model is:

| Actual / Predicted | Benign (B) | Malignant (M) |
|---|---:|---:|
| Benign (B) | 72 | 0 |
| Malignant (M) | 4 | 38 |

The Linear model correctly classified 110 out of 114 test samples. It classified four malignant samples as benign.

### 6.5 ROC-AUC Result

The RBF model achieved a ROC-AUC score of:

**0.9947**

A value close to 1 indicates that the model has a strong ability to distinguish between the two classes on this test split. It is a threshold-independent evaluation measure, unlike accuracy, which is calculated using the model's selected classification threshold.

---

## 7. Data Visualization

Several visualizations are generated to better understand the data and evaluate the models.

### 7.1 SVM Performance Comparison

A bar chart compares Accuracy, Precision, Recall, and F1-score for the Linear and RBF kernels.

This visualization makes it easier to compare the two models across the selected metrics. In this experiment, the RBF model has higher Accuracy, Recall, and F1-score, while both models have the same Precision.

### 7.2 Confusion Matrix

The confusion matrix displays the number of correct and incorrect predictions for each class.

It helps distinguish between:

- True negatives: Benign samples correctly predicted as benign.
- False positives: Benign samples incorrectly predicted as malignant.
- False negatives: Malignant samples incorrectly predicted as benign.
- True positives: Malignant samples correctly predicted as malignant.

This is especially useful because the two types of classification error do not have the same meaning.

### 7.3 PCA Visualization

Principal Component Analysis (PCA) is used to reduce the original 30-dimensional feature space to two dimensions.

The resulting scatter plot provides a two-dimensional view of the samples and their class distribution.

PCA is used for visualization only. The SVM models are trained using the original 30 input features, not only the two PCA components.

### 7.4 ROC Curve

The ROC curve illustrates the relationship between the True Positive Rate and False Positive Rate at different classification thresholds.

The AUC value summarizes the model's ability to rank positive samples above negative samples across these thresholds.

---

## 8. Results Analysis

Both SVM models achieved strong classification results on the selected test set. However, the RBF kernel performed slightly better overall.

### 8.1 Why Did RBF Perform Better?

The Linear kernel creates a linear decision boundary. This works well when the classes can be separated reasonably using a straight boundary in the feature space.

The RBF kernel can model nonlinear relationships between input features. Since the dataset contains many geometric and statistical measurements, the relationship between these measurements and the diagnosis may not be completely linear.

The more flexible RBF decision boundary may explain its better performance in this experiment.

### 8.2 Important Observations

**1. High Accuracy**

Both models achieved accuracy above 96%, meaning that they correctly classified most samples in the test set.

**2. High Precision**

Both models achieved 100% precision for the malignant class. In this test set, every sample predicted as malignant was actually malignant.

**3. Recall Difference**

The RBF model achieved 92.86% recall, compared with 90.48% for the Linear model. Therefore, the RBF model identified a larger proportion of the actual malignant samples in this split.

**4. RBF Advantage**

The RBF model achieved a higher F1-score (96.30% compared with 95.00%). This indicates a better balance between Precision and Recall in this experiment.

**5. Classification Errors**

The RBF model incorrectly classified three malignant samples as benign, while the Linear model made four such errors. These are false negatives and are particularly important to consider in a medical classification dataset.

**6. Results Depend on the Data Split**

The reported scores come from one train-test split and the selected parameter values. Different splits or parameter settings may produce different results. Cross-validation and systematic hyperparameter tuning would provide a more complete evaluation.

---

## 9. Conclusion

In this project, Support Vector Machine was applied to the Breast Cancer Wisconsin (Diagnostic) dataset to classify tumors into benign and malignant categories.

The dataset contains 569 samples and 30 numerical input features. The diagnosis column was separated as the target variable, and its labels were encoded as 0 for Benign and 1 for Malignant.

Two SVM kernels, Linear and RBF, were trained and evaluated using the same 80/20 train-test split. StandardScaler was included in a Pipeline to scale the features without fitting the scaler on the test data.

The experimental results showed that the RBF kernel achieved better overall performance in this run:

- **97.37% Accuracy**
- **100.00% Precision**
- **92.86% Recall**
- **96.30% F1-score**
- **0.9947 ROC-AUC**

The RBF model correctly classified 111 of the 114 test samples. It classified 72 benign samples and 39 malignant samples correctly, while three malignant samples were predicted as benign.

Overall, the experiment demonstrates how SVM kernels can be compared on a binary classification task and how evaluation metrics and visualizations can help explain model behavior.

**Important:** This is an educational machine learning project. Its results must not be used as a medical diagnosis or as a substitute for professional medical evaluation.

---

## 10. Technologies Used

The following tools and libraries are used in this project:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Loading and manipulating the CSV dataset |
| NumPy | Numerical operations |
| Matplotlib | Creating charts and visualizations |
| Scikit-learn | Data splitting, preprocessing, SVM models, and evaluation |
| Jupyter Notebook | Interactive development and experimentation |

---

## 11. Installation and Usage

### 11.1 Requirements

- Python 3.9 or newer is recommended.
- The dataset file `wdbc.csv` must be located in the `data` directory.
- The required Python libraries must be installed.

### 11.2 Install Dependencies

Run the following command:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Alternatively, if a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

### 11.3 Run the Project

Make sure the project has the expected folder structure and that `data/wdbc.csv` exists.

If the code is in a Jupyter Notebook, open and run the notebook cells in order.

If the code is saved as `main.py`, run:

```bash
python main.py
```

---

## 12. Project Structure

The recommended project structure is:

```text
Breast-Cancer-SVM/
│
├── data/
│   └── wdbc.csv
│
├── main.py
│
├── outputs/
│   ├── all_two_feature_results.csv
│   ├── top_5_two_feature_pairs.csv
│   ├── example_pair_1.png
│   ├── example_pair_2.png
│   ├── example_pair_3.png
│   ├── best_two_feature_pair.png
│   ├── top_1_pair.png
│   ├── top_2_pair.png
│   ├── top_3_pair.png
│   ├── top_4_pair.png
│   └── top_5_pair.png
│
├── README.md
│
└── requirements.txt
```

### File Description

| File / Directory | Description |
|---|---|
| `data/wdbc.csv` | Dataset containing 569 samples, 30 input features, and the diagnosis target. |
| `main.py` | Python code for preprocessing, training, evaluation, and visualization. |
| `outputs/` | Complete pair-search results, Top 5 table, and SVM decision-boundary plots. |
| `README.md` | Project documentation. |
| `requirements.txt` | List of required Python packages. |

---

## 13. Future Improvements

Possible extensions of this project include:

- Hyperparameter tuning using `GridSearchCV`.
- Testing different values of C and Gamma.
- Using Stratified K-Fold cross-validation for a more reliable estimate of model performance.
- Comparing SVM with other classification algorithms, such as Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.
- Evaluating additional metrics, such as Specificity and Matthews Correlation Coefficient.
- Investigating feature selection to determine whether a smaller subset of features can achieve similar performance.
- Studying the effect of different classification thresholds on Precision and Recall.
- Testing the final model on additional independent data.

---

## 14. Notes and Limitations

- The results in this README correspond to one 80/20 train-test split using `random_state=42`.
- The Linear and RBF models use the parameter values described in the Methodology section.
- The reported metrics may change if the dataset, split, preprocessing, or model parameters change.
- A high score on this dataset does not establish that a model is suitable for real-world clinical use.
- The project is intended for learning and experimentation with classification algorithms.

---

## 15. Two-Feature SVM Analysis and Support Vector Visualization

In addition to training SVM models with all 30 input features, the project now performs an exhaustive search using **exactly two input features at a time**.

The target variable remains unchanged in every experiment:

- `X`: Two selected numerical features.
- `Y`: The `diagnosis` column (`B = 0`, `M = 1`).

### 15.1 Exhaustive Feature-Pair Search

There are 30 input features. The number of unique ways to select two features is:

\[
\binom{30}{2} = \frac{30 \times 29}{2} = 435
\]

Every one of these 435 feature pairs is evaluated using both SVM kernels:

- Linear
- RBF

Therefore, the program evaluates **870 pair/kernel configurations** in total.

Each experiment uses the same 80/20 train-test split (`random_state=42`) as the main project. A `StandardScaler` is fitted only on the training data through a Pipeline.

The combinations are ranked primarily by **F1-score**. Recall and Accuracy are used as tie-breakers.

The complete search results are saved to:

`outputs/all_two_feature_results.csv`

The program prints the top 10 configurations in the terminal and separately prints the top 5 unique feature pairs. For the Top 5 list, each feature pair appears only once; if both kernels were tested for the same pair, only its best-ranked kernel result is retained.

### 15.2 Three Example Decision-Boundary Plots

The program generates three example two-feature plots:

1. `radius_mean` vs. `texture_mean`
2. `area_mean` vs. `smoothness_mean`
3. `concavity_worst` vs. `concave_points_worst`

These are illustrative examples only. They do not limit or determine the exhaustive search.

Each plot displays:

- Benign samples
- Malignant samples
- The SVM decision boundary (decision function = 0)
- Margin boundaries (decision function = -1 and +1), when present in the plotted range
- Support vectors, highlighted with hollow circles

The three example plots are saved as:

- `outputs/example_pair_1.png`
- `outputs/example_pair_2.png`
- `outputs/example_pair_3.png`

### 15.3 Best Feature Pair Across All Combinations

After evaluating all 435 feature pairs with both kernels, the best configuration in this experiment was:

| Property | Result |
|---|---|
| Feature 1 | `radius_worst` |
| Feature 2 | `smoothness_worst` |
| Kernel | Linear |
| Accuracy | **97.37%** |
| Precision | **100.00%** |
| Recall | **92.86%** |
| F1-score | **96.30%** |

The best pair was selected from the complete search, not just from the three example plots.

Another pair, `perimeter_worst` and `smoothness_worst` with the Linear kernel, achieved the same scores on this test split. The program selects the first tied result according to the feature-pair search order.

The final best-pair plot is saved as:

`outputs/best_two_feature_pair.png`

It is displayed separately and at a larger width than the Top 5 plots:

<p align="center">
  <strong>Best Two-Feature Combination</strong><br>
  <img src="outputs/best_two_feature_pair.png" width="90%" alt="Best two-feature SVM combination">
</p>

### 15.4 Top 5 Unique Two-Feature Combinations

In addition to the single best pair, the program selects and prints the **Top 5 unique feature pairs**. A pair is included only once, using its best-performing kernel configuration. The ranking uses F1-score first, followed by Recall and Accuracy as tie-breakers.

The Top 5 results from the current run are:

| Rank | Feature 1 | Feature 2 | Kernel | Accuracy | Precision | Recall | F1-score |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | `radius_worst` | `smoothness_worst` | Linear | 97.37% | 100.00% | 92.86% | 96.30% |
| 2 | `perimeter_worst` | `smoothness_worst` | Linear | 97.37% | 100.00% | 92.86% | 96.30% |
| 3 | `area_se` | `concave_points_worst` | Linear | 96.49% | 97.50% | 92.86% | 95.12% |
| 4 | `concavity_mean` | `radius_worst` | Linear | 96.49% | 100.00% | 90.48% | 95.00% |
| 5 | `area_worst` | `smoothness_worst` | Linear | 96.49% | 100.00% | 90.48% | 95.00% |

The program saves the Top 5 table to `outputs/top_5_two_feature_pairs.csv`. Each pair is saved as a **separate image file**. In this README, the five images are arranged two per row so that each plot remains individually readable.

<table>
  <tr>
    <td align="center" width="50%"><strong>Top 1</strong><br><img src="outputs/top_1_pair.png" width="100%" alt="Top 1 feature pair"></td>
    <td align="center" width="50%"><strong>Top 2</strong><br><img src="outputs/top_2_pair.png" width="100%" alt="Top 2 feature pair"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><strong>Top 3</strong><br><img src="outputs/top_3_pair.png" width="100%" alt="Top 3 feature pair"></td>
    <td align="center" width="50%"><strong>Top 4</strong><br><img src="outputs/top_4_pair.png" width="100%" alt="Top 4 feature pair"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><strong>Top 5</strong><br><img src="outputs/top_5_pair.png" width="70%" alt="Top 5 feature pair"></td>
  </tr>
</table>

Each separate plot shows the two classes, the SVM decision boundary, the margins when visible, and the support vectors. The PNG files can also be opened individually from the `outputs/` directory.

### 15.5 Interpreting the Support Vector Plot

The colored points represent the training samples from the two diagnosis classes.

The solid line represents the decision boundary separating the classes. The dashed lines represent the SVM margins. The hollow circles identify the support vectors, which are the training samples that help define the separating boundary.

For the best pair, the two selected features provide a two-dimensional view of the classification problem. This makes the SVM decision boundary and its support vectors easier to inspect than in the original 30-dimensional feature space.

### 15.6 Important Note

The best two-feature result is based on the same single train-test split used throughout the project. Searching many feature combinations can lead to optimistic selection results on a particular test split. Cross-validation or a separate final holdout set should be used for a more reliable estimate of generalization performance.

This analysis is intended for educational visualization and model comparison, not medical diagnosis.

