# 🌲 Forest Cover Type Prediction (Covertype Dataset)

## 📌 Project Overview
This project tackles the **Forest Cover Type Prediction** problem using the [Covertype dataset (UCI)](https://archive.ics.uci.edu/ml/datasets/covertype).  
The task is to predict the type of forest cover (7 classes) based on cartographic and environmental features such as elevation, slope, soil type, and distances to hydrology, roads, and fire points.

The dataset is widely used for **multi-class classification benchmarks** in machine learning.

---

## 🎯 Objectives
- Preprocess and explore the Covertype dataset.
- Train and evaluate multiple classification models:
  - Decision Tree
  - Random Forest
  - XGBoost
- Visualize performance using:
  - Confusion matrices
  - Feature importance plots
- (Bonus) Compare models and tune hyperparameters.

---

## 📂 Dataset
- **Source:** UCI Covertype dataset  
- **Rows:** ~581,000 instances  
- **Features:** 54 (cartographic & environmental attributes)  
- **Target:** `Cover_Type` (7 forest cover classes)

**Example features:**
- `Elevation`
- `Slope`
- `Aspect`
- `Hillshade` (at different times)
- `Soil_Type1`–`Soil_Type40`
- `Wilderness_Area1`–`Wilderness_Area4`

---

## ⚙️ Methodology

### 1. Data Preprocessing
- Target variable `Cover_Type` was shifted from **1–7 → 0–6** for model compatibility.
- Train-test split: **80% training / 20% testing** with stratification to preserve class distribution.

### 2. Models Implemented
- **DecisionTreeClassifier**: baseline single tree.
- **RandomForestClassifier**: ensemble of 200 trees.
- **XGBClassifier (XGBoost)**: gradient boosting with tuned hyperparameters.

### 3. Evaluation
- Accuracy comparison.
- Confusion matrices for class-level performance.
- Feature importance visualization across models.

---

## 📊 Results

### Accuracy Scores
- **Decision Tree:** 93.90%  
- **Random Forest:** **95.41%** (Best)  
- **XGBoost:** 84.61%  

> 🔎 **Observation:**  
Random Forest outperformed both Decision Tree and XGBoost in this setup.  
XGBoost underperformed, likely due to hyperparameters or dataset scale (can be improved with further tuning).

---

### Confusion Matrix Example
Decision Tree (others also plotted):
![Confusion Matrix Example](plots/Confusion_matrix.png)

---

### Feature Importance
Comparison of top 15 features across Decision Tree, Random Forest, and XGBoost:

- **Most important feature overall:** `Elevation`  
- Other strong predictors:  
  - `Horizontal_Distance_To_Roadways`  
  - `Hillshade_9am`  
  - `Soil_Type` indicators  

![Feature Importances](plots/Feature_importance.png)

---

## 📌 Key Takeaways
- Random Forest achieved the **highest accuracy (95.4%)** with balanced performance across classes.
- XGBoost, while powerful, required deeper hyperparameter tuning to beat Random Forest here.
- Feature analysis confirms **Elevation and distance-related features** are the strongest predictors.
- Ensemble methods (RF/XGBoost) handle this large, high-dimensional dataset better than a single decision tree.

---

## 🚀 Future Improvements
- Apply **grid search / randomized search** for XGBoost hyperparameters.  
- Try **LightGBM or CatBoost** for potentially better performance.  
- Add **cross-validation** for more robust accuracy estimates.  
- Experiment with **dimensionality reduction (PCA/feature selection)** to speed up training.

---

## 🛠️ Tech Stack
- **Python**
- **scikit-learn**
- **XGBoost**
- **NumPy, Pandas, Matplotlib**

---
