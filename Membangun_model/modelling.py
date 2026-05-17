import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

# Load data
X_train = pd.read_csv('diabetes_preprocessing/X_train.csv')
X_test = pd.read_csv('diabetes_preprocessing/X_test.csv')
y_train = pd.read_csv('diabetes_preprocessing/y_train.csv').values.ravel()
y_test = pd.read_csv('diabetes_preprocessing/y_test.csv').values.ravel()

# Setup MLflow lokal
mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Diabetes_Prediction")

# Aktifkan autolog
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="RF_Basic_Autolog"):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")