
print("Starting script...")
import sys
print("Importing joblib...")
import joblib
print("Importing sklearn...")
import sklearn
print("Imports done.")

try:
    print("Loading model...")
    model = joblib.load('random_forest_model.joblib')
    print("Model loaded.")
    print(f"Type: {type(model)}")
    print(f"Model keys: {model.__dict__.keys() if hasattr(model, '__dict__') else 'No dict'}")
    
    if hasattr(model, 'steps'):
        print("Model is a Pipeline.")
        for name, step in model.steps:
            print(f"Step: {name}, Type: {type(step)}")
    else:
        print("Model is likely a standalone estimator.")
        if hasattr(model, 'n_features_in_'):
            print(f"Features in: {model.n_features_in_}")
        if hasattr(model, 'feature_names_in_'):
            print(f"Feature names: {model.feature_names_in_}")
            
except Exception as e:
    print(f"Error: {e}")
