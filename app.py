import streamlit as st
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

# Custom CSS for dark/neutral professional theme
st.markdown("""
    <style>
    .main {
        background-color: #1E1E1E;
        color: #E0E0E0;
    }
    h1, h2, h3 {
        color: #FFFFFF;
    }
    .stSlider > div > div > div > div {
        background-color: #4CAF50;
    }
    .risk-low {
        color: #4CAF50;
        font-weight: bold;
        font-size: 24px;
    }
    .risk-medium {
        color: #FFC107;
        font-weight: bold;
        font-size: 24px;
    }
    .risk-high {
        color: #F44336;
        font-weight: bold;
        font-size: 24px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 30px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("BugRank — Software Bug Severity Prediction")
st.write("Predict software bug severity based on code metrics to prioritize debugging efforts.")

@st.cache_resource
def load_models():
    model = joblib.load('model.joblib')
    preprocessor = joblib.load('preprocessor.joblib')
    columns = joblib.load('columns.joblib')
    return model, preprocessor, columns

try:
    model, preprocessor, columns = load_models()
except Exception as e:
    st.error(f"Error loading models. Have you trained the model yet? Details: {e}")
    st.stop()

# Define default/average values for all KC1 features (approximation based on typical metrics)
# In reality, this would be computed from the dataset, but we mock typical ranges here.
default_values = {col: 0.0 for col in columns}
# Let's set some specific defaults if we know them, otherwise 0 or 1 is fine.
for col in columns:
    if 'v' in col.lower() or 'l' in col.lower() or 'c' in col.lower() or 'd' in col.lower() or 'e' in col.lower():
        default_values[col] = 1.0

# Identify top features to show as sliders
# Assuming common important ones are loc, v(g), ev(g), iv(g), n, v, l, d, i, e, b, t, lOBlank, lOCode, lOComment, lOInactive, locCodeAndComment, uniq_Op, uniq_Opnd, total_Op, total_Opnd, branchCount
top_features = ['loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l']
# If the exact names differ, we just pick the first 7 from columns
actual_top_features = [col for col in columns if col in top_features]
if len(actual_top_features) < 5:
    actual_top_features = columns[:7]

advanced_features = [col for col in columns if col not in actual_top_features]

st.header("Code Metrics Input")

demo_mode = st.checkbox("Demo Mode (High Risk Example)")

high_risk_values = {
    'loc': 83.0, 'v(g)': 11.0, 'ev(g)': 1.0, 'iv(g)': 11.0, 'n': 171.0,
    'v': 927.89, 'l': 0.04, 'd': 23.04, 'i': 40.27, 'e': 21378.61,
    'b': 0.31, 't': 1187.7, 'lOCode': 65.0, 'lOComment': 10.0, 'lOBlank': 6.0,
    'locCodeAndComment': 0.0, 'uniq_Op': 18.0, 'uniq_Opnd': 25.0,
    'total_Op': 107.0, 'total_Opnd': 64.0, 'branchCount': 21.0
}

input_data = {}

col1, col2 = st.columns(2)

# Top 5-7 important features as sliders
with col1:
    st.subheader("Key Metrics")
    for feature in actual_top_features[:len(actual_top_features)//2 + 1]:
        default_val = high_risk_values.get(feature, default_values.get(feature, 1.0)) if demo_mode else default_values.get(feature, 1.0)
        max_val = max(100.0, default_val * 2.0)
        input_data[feature] = st.slider(f"{feature}", 0.0, float(max_val), float(default_val), 1.0)

with col2:
    st.write("") # padding
    st.write("")
    for feature in actual_top_features[len(actual_top_features)//2 + 1:]:
        default_val = high_risk_values.get(feature, default_values.get(feature, 1.0)) if demo_mode else default_values.get(feature, 1.0)
        max_val = max(100.0, default_val * 2.0)
        input_data[feature] = st.slider(f"{feature}", 0.0, float(max_val), float(default_val), 1.0)

# Expandable Advanced Settings for the rest
with st.expander("Advanced Settings (Other Metrics)"):
    for feature in advanced_features:
        default_val = high_risk_values.get(feature, default_values.get(feature, 1.0)) if demo_mode else default_values.get(feature, 1.0)
        input_data[feature] = st.number_input(f"{feature}", value=float(default_val), format="%.2f")

# Predict button
if st.button("Predict Bug Severity"):
    # Prepare input DataFrame
    input_df = pd.DataFrame([input_data])[columns] # Ensure column order matches training
    
    # Preprocess
    input_scaled = preprocessor.transform(input_df)
    
    # Predict Probability
    prob = model.predict_proba(input_scaled)[0, 1]
    
    # Determine Tier
    if prob < 0.4:
        tier = "Low"
        css_class = "risk-low"
    elif prob <= 0.7:
        tier = "Medium"
        css_class = "risk-medium"
    else:
        tier = "High"
        css_class = "risk-high"
        
    st.markdown("---")
    st.subheader("Prediction Results")
    
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric(label="Defect Risk Score", value=f"{prob:.2%}")
    with col_res2:
        st.markdown(f"Severity Tier: <span class='{css_class}'>{tier}</span>", unsafe_allow_html=True)
        
    # SHAP Explanation
    st.subheader("Feature Contribution (SHAP)")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_scaled)
    
    # Generate SHAP bar plot
    fig = plt.figure(figsize=(10, 4))
    # Note: Using the single instance shap_values[0] for plotting a bar chart
    # shap_values from TreeExplainer might be a list (for classification) or an array
    if isinstance(shap_values, list):
        shap_val_to_plot = shap_values[1][0] # class 1
    else:
        shap_val_to_plot = shap_values[0]
        
    shap.bar_plot(shap_val_to_plot, feature_names=columns, max_display=10, show=False)
    st.pyplot(fig)
    
    # Save this plot to plots dir as sample output for report
    fig.savefig('plots/sample_shap_output.png', bbox_inches='tight')
