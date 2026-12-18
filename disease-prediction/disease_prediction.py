"""CodeAlpha Task 4 — Disease Prediction from Medical Data.
Dataset: Pima Indians Diabetes (OpenML id 37).
Models: Logistic Regression, Random Forest, SVM. Metrics: precision, recall, F1, ROC-AUC.
Recall matters most here: missing a sick patient costs more than a false alarm.
"""
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = fetch_openml(data_id=37, as_frame=True)  # diabetes
X, y = data.data.copy(), (data.target == "tested_positive").astype(int)
# zeros in these columns are missing values, not real measurements
for col in ["plas", "pres", "skin", "insu", "mass"]:
    X[col] = X[col].replace(0, np.nan)
print(X.shape, "positive rate:", round(y.mean(), 3))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

for name, model in [
    ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")),
    ("SVM (RBF)", SVC(probability=True, class_weight="balanced")),
]:
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    print("\n===", name, "===")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["healthy", "diabetic"]))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
