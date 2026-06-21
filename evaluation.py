#evaluation engine
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
def evaluate_regression_performance(model_name, y_true, y_pred):
  """computes and prints clean regression diagnostic scores"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"=== {model_name} Evaluation Summary ===")
    print(f"Mean Absolute Error (MAE) : {mae:.2f} minutes")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes")
    print(f"Coefficient of Determination (R²): {r2:.2f}\n")
    return {"MAE":mae, "RMSE": rmse, "R2": r2}
def evaluate_classification_performance(model_name, y_true, y_pred, y_prob):
  """Computes and prints classification diagnostic metrics"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)

    print(f"=== {model_name} Classification Metrics ===")
    print(f"Accuracy         : {acc:.2f}")
    print(f"Precision        : {prec:.2f}")
    print(f"Recall (Sens.)   : {rec:.2f}")
    print(f"F1-Score         : {f1:.2f}")
    print(f"ROC-AUC Score    : {auc:.2f}\n")
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "AUC": auc}




  


  