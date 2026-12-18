"""CodeAlpha Task 1 — Credit Scoring Model.
Dataset: tUCI Satlog German Credit (fetched via OpenML, id 31).
Models: Logistic Regression, Random Forest. Metrics: precision, recall, F1, ROC-AUC.
"""
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

data = fetch_openml(data_id=31, as_frame=True)  # German credit
X, y = data.data, (data.target == "bad").astype(int)  # 1 = bad credit risk
print(X.shape, "default rate:", round(y.mean(), 3))

cat = X.select_dtypes(include=["category", "object"]).columns.tolist()
num = [c for c in X.columns if c not in cat]
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", StandardScaler(), num),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

for name, model in [
    ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")),
]:
    pipe = make_pipeline(pre, model)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    print("\n===", name, "===")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["good", "bad"]))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
