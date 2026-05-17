import mlflow
import mlflow.sklearn
import dagshub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

# Inisialisasi DagsHub
dagshub.init(repo_owner='rizkimauln', repo_name='msml-diabetes', mlflow=True)

mlflow.set_experiment("Diabetes_Tuning")

# Load data
X_train = pd.read_csv('diabetes_preprocessing/X_train.csv')
X_test = pd.read_csv('diabetes_preprocessing/X_test.csv')
y_train = pd.read_csv('diabetes_preprocessing/y_train.csv').values.ravel()
y_test = pd.read_csv('diabetes_preprocessing/y_test.csv').values.ravel()

# Hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

with mlflow.start_run(run_name="RF_Tuned_Manual"):
    # Grid search
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    # Prediksi
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:,1]

    # === MANUAL LOG PARAMETER ===
    for k, v in grid.best_params_.items():
        mlflow.log_param(k, v)

    # === MANUAL LOG METRIK (setara autolog) ===
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred))
    mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba))
    mlflow.log_metric("training_score", grid.best_score_)

    # === ARTEFAK TAMBAHAN 1: Confusion Matrix PNG ===
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.savefig('training_confusion_matrix.png', dpi=100, bbox_inches='tight')
    mlflow.log_artifact('training_confusion_matrix.png')
    plt.close()

    # === ARTEFAK TAMBAHAN 2: Metric Info JSON ===
    metric_info = {
        'best_params': grid.best_params_,
        'cv_score': grid.best_score_,
        'test_accuracy': accuracy_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred),
        'test_recall': recall_score(y_test, y_pred),
        'test_f1': f1_score(y_test, y_pred),
        'test_roc_auc': roc_auc_score(y_test, y_proba)
    }
    with open('metric_info.json','w') as f:
        json.dump(metric_info, f, indent=4)
    mlflow.log_artifact('metric_info.json')

   # === ARTEFAK TAMBAHAN 3: HTML Estimator ===
    from sklearn.utils import estimator_html_repr
    with open('estimator.html','w', encoding='utf-8') as f:
        f.write(estimator_html_repr(best_model))
    mlflow.log_artifact('estimator.html')

    # === ARTEFAK TAMBAHAN 4: ROC Curve ===
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC={roc_auc_score(y_test,y_proba):.3f}')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curve'); plt.legend()
    plt.savefig('roc_curve.png', dpi=100, bbox_inches='tight')
    mlflow.log_artifact('roc_curve.png')
    plt.close()

    # Log model
    mlflow.sklearn.log_model(best_model, "model")

    print("Best params:", grid.best_params_)
    print("Test accuracy:", accuracy_score(y_test, y_pred))