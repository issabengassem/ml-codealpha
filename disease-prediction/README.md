# Disease Prediction — CodeAlpha Task 4
Predicting diabetes from medical measurements (Pima Indians Diabetes, 768 patients, 8 features, via OpenML).
Cleaning: zeros in glucose/blood pressure/skin/insulin/BMI are missing values, replaced by median imputation. Scaling + stratified 80/20 split + class weighting.
Models: Logistic Regression, Random Forest, SVM (RBF).
Results (test set): Random Forest best ROC-AUC 0.831, diabetic recall 0.70, precision 0.62. SVM recall 0.72.
Reading: recall matters most in medicine — missing a sick patient costs more than a false alarm that triggers one more test.
Run: pip install scikit-learn pandas && python disease_prediction.py
