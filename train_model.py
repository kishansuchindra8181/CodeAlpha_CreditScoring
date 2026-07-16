# ==========================================
# CREDIT SCORING MODEL
# CodeAlpha Internship
# ==========================================

# ========= IMPORT LIBRARIES =========

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ========= LOAD DATASET =========

print("="*60)
print("Loading Dataset...")
print("="*60)

df = pd.read_excel("dataset/credit_scoring_dataset.xlsx")

print("\nFirst 5 Rows\n")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information\n")
print(df.info())

print("\nMissing Values\n")
print(df.isnull().sum())

# ========= DATA CLEANING =========

df = df.drop_duplicates()

print("\nDuplicates Removed Successfully")

# ========= FEATURES & TARGET =========

X = df.drop("loan_status", axis=1)

y = df["loan_status"]

print("\nFeatures Selected Successfully")

# ========= TRAIN TEST SPLIT =========

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42

)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

print("\nData Ready For Training")
print("="*60)
# ==========================================
# LOGISTIC REGRESSION
# ==========================================

print("\n")
print("="*60)
print("Training Logistic Regression...")
print("="*60)

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print("\nLogistic Regression Results")

print("Accuracy  :", accuracy_score(y_test, lr_pred))
print("Precision :", precision_score(y_test, lr_pred))
print("Recall    :", recall_score(y_test, lr_pred))
print("F1 Score  :", f1_score(y_test, lr_pred))
print("ROC AUC   :", roc_auc_score(y_test, lr_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, lr_pred))

print("\nClassification Report")
print(classification_report(y_test, lr_pred))


# ==========================================
# DECISION TREE
# ==========================================

print("\n")
print("="*60)
print("Training Decision Tree...")
print("="*60)

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("\nDecision Tree Results")

print("Accuracy  :", accuracy_score(y_test, dt_pred))
print("Precision :", precision_score(y_test, dt_pred))
print("Recall    :", recall_score(y_test, dt_pred))
print("F1 Score  :", f1_score(y_test, dt_pred))
print("ROC AUC   :", roc_auc_score(y_test, dt_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, dt_pred))

print("\nClassification Report")
print(classification_report(y_test, dt_pred))


# ==========================================
# RANDOM FOREST
# ==========================================

print("\n")
print("="*60)
print("Training Random Forest...")
print("="*60)

rf = RandomForestClassifier(

    n_estimators=200,
    random_state=42

)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\nRandom Forest Results")

print("Accuracy  :", accuracy_score(y_test, rf_pred))
print("Precision :", precision_score(y_test, rf_pred))
print("Recall    :", recall_score(y_test, rf_pred))
print("F1 Score  :", f1_score(y_test, rf_pred))
print("ROC AUC   :", roc_auc_score(y_test, rf_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report")
print(classification_report(y_test, rf_pred))
# ==========================================
# BEST MODEL SELECTION
# ==========================================

print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

models = {
    "Logistic Regression": accuracy_score(y_test, lr_pred),
    "Decision Tree": accuracy_score(y_test, dt_pred),
    "Random Forest": accuracy_score(y_test, rf_pred)
}

for name, score in models.items():
    print(f"{name} : {score:.4f}")

best_model_name = max(models, key=models.get)

print("\nBest Model :", best_model_name)

# ==========================================
# SAVE BEST MODEL
# ==========================================

if best_model_name == "Logistic Regression":
    best_model = lr
elif best_model_name == "Decision Tree":
    best_model = dt
else:
    best_model = rf

joblib.dump(best_model, "model/credit_model.pkl")

print("\nModel Saved Successfully!")
print("Location : model/credit_model.pkl")

# ==========================================
# FEATURE IMPORTANCE (Random Forest)
# ==========================================

print("\n" + "="*60)
print("FEATURE IMPORTANCE")
print("="*60)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)

# ==========================================
# PROJECT COMPLETED
# ==========================================

print("\n" + "="*60)
print("CREDIT SCORING MODEL COMPLETED SUCCESSFULLY")
print("="*60)