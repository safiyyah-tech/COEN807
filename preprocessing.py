"""
COEN807: Last-Mile Logistic Optimizaation preprocessing pipeline
Author: [Mahmud SafiyyaH Abdullah](P25EGCP8003)"""
import numpy as np 
imImport pandas as pd
From sklearn.base import BaseEstimator, TransformerMixin
From sklearn.preprocessing import StandardScaler
Class LogisticsDataPreprocessor(BaseEstimator, TransformerMixin):
def __init__(self, target_col='Delivery_Time_Delta', winsor_lower=0.01, winsor_upper=0.99):
        self.target_col = target_col
        self.winsor_lower = winsor_lower
        self.winsor_upper = winsor_upper
        self.lga_target_means_ = {}
        self.scalar_ = StandardScaler()
        self.continous_features = ['Distance_KM_Log']
        self.lga_global_mean_ = y.mean()
      # Compute target encoding mappings for destinatin LGAs
      lga_means = X_copy.groupby('LGA_Destination')['__target'].mean()
      self.lga_target_means_ = lga_means.to_dict()
  return self
def transform(self, X, y=None):
    df = X.copy()
    # 1. Spatial Imputation using localized defaults
    if 'Road_Condition_Index' in df.columns:
      # For missing road conditions, fallback gracefully to structural median
      df['Road_Condition_Index'] = df['Road_Condition_Index'].fillna(3.0)
    if ‘Distance_KM’ in df.columns:
      df['Distance_KM'] = df['Distance_KM'].fillna(df['Distance_KM'].median())
      # 2. Log-transformation to minimize skewness
      df['Distance_KM_Log'] = np.log1p(df['Distance_KM'])
     # 3. Apply target encoding maps for LGAs with smooth fallback
    if 'LGA_Destination' in df.columns:
      df['LGA_Encoded'] = df['LGA_Destination'].map(self.lga_target_means_).fillna(self.lga_global_mean_)
    else:
      df[‘LGA_Encoded’] = self.lga_global_mean_
    # 4. Label encode nominal categorical features manually
    Weather_map = {‘Clear’: 0, ‘Harmattan_Haze’: 1, ‘Rainy’: 2}
    if 'Weather_Condition' in df.columns:
      df['Weather_Encoded'] = df['Weather_Condition'].map(weather_map).fillna(0)
      time_map = {'Morning': 0, 'Afternoon': 1, 'Evening': 2}
      if 'Time_of_Day' in df.columns:
        df['Time_of_Day_Encoded'] = df['Time_of_Day'].map(time_map).fillna(0)
    # Build clean numerical feature matrix
    feature_cols = ['Distance_KM_Log', 'Road_Condition_Index', 'LGA_Encoded', 'Weather_Encoded', 'Time_of_Day_Encoded']
    # Fit scale adjustments on continuous inputs if needed
    transformed_features = df[feature_cols].copy()
    return transformed_features
def winsorize_target(self, y):
  """ Caps extreme tails in the target array to isolate optimization from severe noise """
  y_capped = np.copy(y)
  lower_bound = np.quantile(y_capped, self.winsor_lower)
  upper_bound = np.quantile(y_capped, self.winsor_upper)
  y_capped[y_capped < lower_bound] = lower_bound
  y_capped[y_capped > upper_bound] = upper_bound
  return y_capped
    
        
      
      
    
    
  
    