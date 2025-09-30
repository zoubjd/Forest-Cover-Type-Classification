import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.datasets import make_classification # ts creates a random n-class classification dataset (basically pulls a new set out of its ahh)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score


customers_data = pd.read_csv('covtype.csv')
print(customers_data.columns)
features = customers_data.columns[:-1]
print("Features:", features)

y = customers_data['Cover_Type'] - 1  # Assuming classes are labeled from 1 to 7, we convert them to 0-6 for easier handling
X = customers_data.drop(columns=['Cover_Type'])


X = X.values

# stratisfy basically means that the proportion of each class in the target variable is maintained in both the training and testing sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = DecisionTreeClassifier()
clf = clf.fit(X_train, y_train)

predictions = clf.predict(X_test)

rfc = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rfc.fit(X_train, y_train)
rfc_predictions = rfc.predict(X_test)

xgb_clf = xgb.XGBClassifier(
    objective="multi:softmax",   # multiclass classification
    num_class=7,                 # number of classes in your target
    eval_metric="mlogloss",      # loss function for multiclass
    use_label_encoder=False,     
    n_estimators=200,            # number of boosting rounds (trees)
    learning_rate=0.1,           # how much each tree corrects the previous ones
    max_depth=6,                 # depth of each tree
    subsample=0.8,               # use 80% of data for each tree (avoids overfitting)
    colsample_bytree=0.8,        # use 80% of features for each tree
    random_state=42
)

# Train
xgb_clf.fit(X_train, y_train)

# Predict
y_pred = xgb_clf.predict(X_test)

# Evaluate

# print("Predictions:", predictions)
"""for i in range(len(predictions)):
    print(f"Predicted: {predictions[i]}, Actual: {y_test.values[i]}")"""

print("Accuracy DecisionTreeClassifier:", clf.score(X_test, y_test) * 100)
print("Accuracy RandomForestClassifier:", rfc.score(X_test, y_test) * 100)
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred) * 100)

cm = confusion_matrix(y_test, predictions, labels=clf.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot()
plt.show()

subset_X = X_test[:1000]
subset_y = y_test[:1000]
#result_clf = permutation_importance(clf, subset_X, subset_y, n_repeats=5, random_state=42)
importances = clf.feature_importances_

importances_rfc = rfc.feature_importances_
xgb_importances = xgb_clf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(12,6))
indices = np.argsort(importances_rfc)[::-1]  # sort by RF importance
plt.bar(range(15), importances[indices][:15], alpha=0.6, label="DecisionTree")
plt.bar(range(15), importances_rfc[indices][:15], alpha=0.6, label="RandomForest")
plt.bar(range(15), xgb_importances[indices][:15], alpha=0.6, label="XGBoost")
plt.xticks(range(15), [features[i] for i in indices[:15]], rotation=90)
plt.title("Top 15 Feature Importances (RF vs XGB)")
plt.legend()
plt.show()

