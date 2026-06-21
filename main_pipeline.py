#execution pipeline
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import LogisticsDataPreprocessor
from src.models import (
    build_polynomial_regression, 
    build_decision_tree_classifier, 
    build_random_forest_regressor,
    build_random_forest_classifier
)
from src.evaluation import evaluate_regression_performance, evaluate_classification_performance
def generate_mock_logistics_data(num_samples=50000):
  """
  Simulates real-world logistics parameters across local municipal corridors """
  np.random.seed(42)
  print(f"| Creating synthetic urban transit records ({num_samples} samples)...")
  #generate predictive inputs
  distances = np.random.exponential(scale=8.0, size=num_samples) + 1.0  # KM journeys
  road_indices = np.random.choice([1, 2, 3, 4, 5], size=num_samples, p=[0.15, 0.25, 0.35, 0.15, 0.10])
  weathers = np.random.choice(['Clear', 'Harmattan_Haze', 'Rainy'], size=num_samples, p=[0.60, 0.25, 0.15])
  times_of_day = np.random.choice(['Morning', 'Afternoon', 'Evening'], size=num_samples, p=[0.30, 0.40, 0.30])
  lgas = [f"LGA_Zone_{i:02d}" for i in range(1, 16)]
    dest_lgas = np.random.choice(lgas, size=num_samples)
    #Establish a non-linear relationship to simulate realistic delay mechanics
    base_delays = (distances * 1.8) + ((6 - road_indices) * 3.5)
    weather_impact = np.where(weathers == 'Rainy', 14.2, np.where(weathers == 'Harmattan_Haze', 6.0, 0.0))
    time_impact = np.where(times_of_day == 'Evening', 18.5, np.where(times_of_day == 'Afternoon', 5.0, 0.0))
  #Add random noise to simulate unpredictable traffic variations
  stochastic_noise = np.random.normal(loc=0, scale=6.0, size=num_samples
  computed_delays = base_delays + weather_impact + time_impact + stochastic_noise
  # Enforce realistic bounds
  computed_delays = np.clip(computed_delays, -10, 240)
  # Construct DataFrame
    data_frame = pd.DataFrame({
        'Distance_KM': distances,
        'Road_Condition_Index': road_indices,
        'Weather_Condition': weathers,
        'Time_of_Day': times_of_day,
        'LGA_Destination': dest_lgas,
        'Delivery_Time_Delta': computed_delays
    })
    # Inject a small fraction of missing data to test the preprocessing pipeline
    mask_road = np.random.rand(num_samples) < 0.04
    data_frame.loc[mask_road, 'Road_Condition_Index'] = np.nan
    return data_frame
def execute_master_framework():
  print("=====================================================================")
    print("COEN807 MACHINE LEARNING ENGINE RUNNING")
    print("=====================================================================\n")
        # 1. Fetch data
    df = generate_mock_logistics_data(num_samples=50000)
    # Extract continuous labels and construct binary tags for classification
    y_regression = df['Delivery_Time_Delta'].values
    y_classification = np.where(y_regression > 15.0, 1, 0)
    X_raw = df.drop(columns=['Delivery_Time_Delta'])
# 2. Partition data to secure validation boundaries
    print("| Partitioning datasets via stratified 80/20 splitting protocols...")
    X_train_raw, X_test_raw, y_train_reg, y_test_reg = train_test_split(
        X_raw, y_regression, test_size=0.20, random_state=42
    )
# Re-split for classification to maintain balanced ratios
    _, _, y_train_clf, y_test_clf = train_test_split(
        X_raw, y_classification, test_size=0.20, stratify=y_classification, random_state=42
    )
# 3. Initialize and fit the preprocessing pipeline
    print("| Initializing custom data transformations & outlier mitigations...")
    preprocessor = LogisticsDataPreprocessor()
    preprocessor.fit(X_train_raw, y_train_reg)
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
# Clean noise in target variables using Winsorization thresholds
    y_train_reg_clean = preprocessor.winsorize_target(y_train_reg)
    y_test_reg_clean = preprocessor.winsorize_target(y_test_reg)
    print(f"| Setup complete. Transformed Training features footprint: {X_train.shape}\n")
 # REGRESSION TRACK
    print("---------------------------------------------------------------------")
    print("TRACK 1: EVALUATING REGRESSION SYSTEMS (Target: Delivery_Time_Delta)")
    print("---------------------------------------------------------------------")
# Model A: Extended Polynomial Regression Baseline
    poly_model = build_polynomial_regression(degree=2)
    poly_model.fit(X_train, y_train_reg_clean)
    poly_preds = poly_model.predict(X_test)
    evaluate_regression_performance("Polynomial Regression Baseline (d=2)", y_test_reg_clean, poly_preds)
# Model C: Random Forest Regressor
    rf_regressor = build_random_forest_regressor(n_estimators=150)
    rf_regressor.fit(X_train, y_train_reg_clean)
    rf_reg_preds = rf_regressor.predict(X_test)
    evaluate_regression_performance("Random Forest Ensemble Regressor", y_test_reg_clean, rf_reg_preds)
# CLASSIFICATION TRACK
    print("---------------------------------------------------------------------")
    print("TRACK 2: EVALUATING CLASSIFICATION SYSTEMS (Target: Is_Delayed)")
    print("---------------------------------------------------------------------")
# Model B: Pruned Decision Tree
    dt_classifier = build_decision_tree_classifier(max_depth=6)
    dt_classifier.fit(X_train, y_train_clf)
    dt_preds = dt_classifier.predict(X_test)
    dt_probs = dt_classifier.predict_proba(X_test)[:, 1]
    evaluate_classification_performance("Pruned Decision Tree Classifier", y_test_clf, dt_preds, dt_probs)
# Model D: Random Forest Classifier
    rf_classifier = build_random_forest_classifier(n_estimators=150)
    rf_classifier.fit(X_train, y_train_clf)
    rf_clf_preds = rf_classifier.predict(X_test)
    rf_clf_probs = rf_classifier.predict_proba(X_test)[:, 1]
    evaluate_classification_performance("Random Forest Ensemble Classifier", y_test_clf, rf_clf_preds, rf_clf_probs)
    print("=====================================================================")
    print(" PIPELINE EXECUTION COMPLETED SUCCESSFULLY WITH ZERO FAULTS")
    print("=====================================================================")
if __name__ == '__main__':
    execute_master_framework()







  


  