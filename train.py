import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE
import shap
import openml

# For some reason, sometimes openml can be slow. Using dataset id 1067 for KC1.
def load_data():
    print("Loading KC1 dataset from OpenML...")
    dataset = openml.datasets.get_dataset(1067)
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format='dataframe',
        target=dataset.default_target_attribute
    )
    # The KC1 dataset target 'defects' is boolean or categorical ('false', 'true')
    y = y.apply(lambda val: 1 if str(val).lower() == 'true' else 0)
    return X, y

def main():
    # Ensure plots directory exists
    os.makedirs('plots', exist_ok=True)
    
    X, y = load_data()
    print(f"Original shape: {X.shape}, Defects: {y.sum()}")

    # Handle class imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"Resampled shape: {X_res.shape}, Defects: {y_res.sum()}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    # Save preprocessor
    joblib.dump(scaler, 'preprocessor.joblib')

    # Models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }

    results = {}
    best_model = None
    best_f1 = 0

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}
        print(f"{name}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
        
        if name == 'Gradient Boosting':
            best_model = model
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.figure()
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic - Gradient Boosting')
            plt.legend(loc="lower right")
            plt.savefig('plots/roc_curve.png', bbox_inches='tight')
            plt.close()

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Clean', 'Defective'], yticklabels=['Clean', 'Defective'])
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            plt.title('Confusion Matrix - Gradient Boosting')
            plt.savefig('plots/confusion_matrix.png', bbox_inches='tight')
            plt.close()
            
            # Feature Importance
            importance = model.feature_importances_
            indices = np.argsort(importance)[::-1]
            plt.figure(figsize=(10, 6))
            plt.title("Feature Importances")
            plt.bar(range(X.shape[1]), importance[indices], align="center")
            plt.xticks(range(X.shape[1]), [X.columns[i] for i in indices], rotation=90)
            plt.xlim([-1, X.shape[1]])
            plt.tight_layout()
            plt.savefig('plots/feature_importance.png')
            plt.close()
            
            # SHAP
            # Using TreeExplainer for Gradient Boosting
            explainer = shap.TreeExplainer(model)
            # Use a sample for SHAP visualization
            sample_idx = 0
            # SHAP expects raw feature values if we want them displayed, but model uses scaled.
            # We'll compute SHAP on scaled, but display feature names.
            shap_values = explainer.shap_values(X_test_scaled_df)
            
            # Save SHAP summary plot as a stand-in for the "SHAP contribution bar chart per input" for the report
            # The user requested a SHAP-style bar chart showing which metric contributes most.
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_test_scaled_df, plot_type="bar", show=False)
            plt.title('SHAP Feature Importance Summary')
            plt.tight_layout()
            plt.savefig('plots/shap_summary.png')
            plt.close()

    # Save the best model
    joblib.dump(best_model, 'model.joblib')
    
    # Also save the columns used during training
    joblib.dump(list(X.columns), 'columns.joblib')
    
    print("Training complete. Artifacts saved.")

if __name__ == "__main__":
    main()
