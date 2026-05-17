import joblib
import pandas as pd
from openml.datasets import get_dataset

def main():
    print("Loading data...")
    dataset = get_dataset(1067)
    X, y, _, _ = dataset.get_data(dataset_format='dataframe', target=dataset.default_target_attribute)
    y = y.apply(lambda val: 1 if str(val).lower() == 'true' else 0)
    
    # Get defective samples
    X_defective = X[y == 1]
    
    print("Loading models...")
    model = joblib.load('model.joblib')
    preprocessor = joblib.load('preprocessor.joblib')
    columns = joblib.load('columns.joblib')
    
    # Scale and predict
    X_defective_scaled = preprocessor.transform(X_defective)
    probs = model.predict_proba(X_defective_scaled)[:, 1]
    
    # Find one with > 0.8
    for i, p in enumerate(probs):
        if p > 0.8:
            print(f"Found high risk sample with prob {p:.4f}:")
            sample = X_defective.iloc[i]
            for col in columns:
                print(f"'{col}': {sample[col]},")
            break

if __name__ == '__main__':
    main()
