# Credit Scoring Model — CodeAlpha Task 1
Classification model assessing creditworthiness (good/bad) from financial history.
Dataset: UCI Statlog German Credit (1000 clients, 20 features), fetched via OpenML.
Approach: one-hot encoding for categorical features, scaling for numeric, stratified 80/20 split, class weighting for the 70/30 imbalance.
Models: Logistic Regression, Random Forest.
Results (test set): Logistic Regression ROC-AUC 0.806, bad-class recall 0.80, precision 0.56. Random Forest ROC-AUC 0.803, recall 0.65, precision 0.61.
Reading: Logistic Regression catches more bad clients (higher recall) at the cost of more false alarms — the right trade-off when a missed default costs more than a refused good client.
Run: pip install scikit-learn pandas && python credit_scoring.py
