"""
Model Architectures
Author:Safiyyah Mahmud Abdullah (P25EGCP8003)
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
def build_polynomial_regression(degree=2):
  """
  Compiles a structured polynomial regression baseline pipeline"""
  return Pipeline([
    ('poly_features', PolynomialFeatures(degree=degree, include_bias=False)),
        ('linear_reg', LinearRegression())
  ])
  def build_decision_tree_classifier(max_depth=6):
    """
    Build a pre-pruned decision tree classifier to balance variance """
    return DecisionTreeClassifier(
        criterion='gini',
        max_depth=max_depth,
        min_samples_leaf=20,
        random_state=42
    )
    def build_random_forest_regression(n_estimators=200):
      """
      Robust ensemble model designed to navigate erratic traffic variations """
      return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
      )
    
  