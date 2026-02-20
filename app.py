"""
Diabetes Risk Prediction System with SHAP-based Explainability
Streamlit Web Application
"""

# Import necessary libraries
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(
    page_title="Diabetes Risk Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean medical UI styling
st.markdown("""
    <style>
    /* Main theme - white background with blue accents */
    .stApp {
        background-color: #ffffff;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e9ecef;
    }
    
    /* Headers */
    h1 {
        color: #1e3a8a;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 600;
    }
    
    h2, h3 {
        color: #1e40af;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Buttons */
    /* Premium Predict Button */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1e40af);
        color: #ffffff !important;
        border-radius: 12px;
        padding: 14px 28px;
        font-weight: 600;
        font-size: 16px;
        border: none;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.4);
    }

/* Hover Effect */
    .stButton > button:hover {
        background: linear-gradient(135deg, #1e40af, #1e3a8a);
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(30, 64, 175, 0.5);
    }

/* Active Click Effect */
    .stButton > button:active {
        transform: scale(0.98);
    }

/* Ensure inner text is white */
    .stButton > button p {
        color: #ffffff !important;
    }

    
    /* Success/Info boxes */
    .stSuccess {
        background-color: #d1fae5;
        border-left: 4px solid #10b981;
    }
    
    /* Risk level indicators */
    .risk-low {
        background-color: #d1fae5;
        color: #065f46;
        padding: 15px;
        border-radius: 8px;
        font-size: 18px;
        font-weight: 600;
        text-align: center;
    }
    
    .risk-moderate {
        background-color: #fef3c7;
        color: #92400e;
        padding: 15px;
        border-radius: 8px;
        font-size: 18px;
        font-weight: 600;
        text-align: center;
    }
    
    .risk-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 15px;
        border-radius: 8px;
        font-size: 18px;
        font-weight: 600;
        text-align: center;
    }
    
    /* Card styling */
    .prediction-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Input labels */
    .stSelectbox label, .stNumberInput label {
        color: #374151;
        font-weight: 500;
    }
    /* Fix faded paragraph text */
    p {
    color: #000000 !important;
    opacity: 1 !important;
    }
    /* Force ALL body text to solid black */
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown span,
    .stMarkdown li,
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] span,
    div[data-testid="stMarkdownContainer"] li,
    small {
        color: #000000 !important;
        opacity: 1 !important;
    }

    /* Fix faded dataframe/table text */
    [data-testid="stDataFrame"] {
        color: #000000 !important;
    }

    [data-testid="stDataFrame"] div {
        color: #000000 !important;
        opacity: 1 !important;
    }

    /* Fix dataframe headers */
    [data-testid="stDataFrame"] thead th {
        color: #000000 !important;
        font-weight: 600 !important;
    }
    table {
        color: #000000 !important;
    }

    table th {
        color: #000000 !important;
        font-weight: 600 !important;
    }

    table td {
        color: #000000 !important;
    }
    /* Fix faded error box text */
    [data-testid="stException"] {
        color: #000000 !important;
        opacity: 1 !important;
    }

    [data-testid="stException"] div {
        color: #000000 !important;
        opacity: 1 !important;
    }

    /* Fix st.error() text */
    .stAlert, .stException {
        color: #000000 !important;
        opacity: 1 !important;
    }

    </style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model():
    """Load the trained model and scaler from joblib file"""
    model, scaler = joblib.load("diabetes_model_full.joblib")
    return model, scaler

# Load the model
model, scaler = load_model()

# Feature names in correct order
FEATURE_NAMES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]


# Display page title
st.title("🏥 Explainable Medical Decision Support System")

# Add subtitle
st.markdown("### AI-powered diabetes risk prediction with SHAP-based explainability.")

# Create sidebar with input form
st.sidebar.header("📋 Patient Information")

# Input fields in sidebar
with st.sidebar.form("patient_form"):
    st.markdown("#### Enter Patient Details")
    
    # Gender selection
    gender = st.selectbox(
        "Gender",
        options=["Female", "Male"],
        index=0,
        help="Select patient's gender"
    )
    gender_value = 0 if gender == "Female" else 1
    
    # Age input
    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=45,
        step=1,
        help="Enter patient's age in years"
    )
    
    # Hypertension selection
    hypertension = st.selectbox(
        "Hypertension",
        options=["No", "Yes"],
        index=0,
        help="Does patient have hypertension?"
    )
    hypertension_value = 0 if hypertension == "No" else 1
    
    # Heart Disease selection
    heart_disease = st.selectbox(
        "Heart Disease",
        options=["No", "Yes"],
        index=0,
        help="Does patient have heart disease?"
    )
    heart_disease_value = 0 if heart_disease == "No" else 1
    
    # Smoking History selection
    smoking_history = st.selectbox(
        "Smoking History",
        options=["never", "No Info", "current", "former", "ever", "not current"],
        index=1,
        help="Patient's smoking history"
    )
    smoking_mapping = {
        "never": 0, "No Info": 1, "current": 2,
        "former": 3, "ever": 4, "not current": 5
    }
    smoking_value = smoking_mapping[smoking_history]
    
    # BMI input
    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=0.1,
        help="Body Mass Index"
    )
    
    # HbA1c Level input
    hba1c_level = st.number_input(
        "HbA1c Level",
        min_value=0.0,
        max_value=20.0,
        value=5.5,
        step=0.1,
        help="Glycated hemoglobin level (percentage)"
    )
    
    # Blood Glucose Level input
    blood_glucose_level = st.number_input(
        "Blood Glucose Level",
        min_value=0,
        max_value=500,
        value=100,
        step=1,
        help="Blood glucose level (mg/dL)"
    )
    
    # Symptoms Section
    st.markdown("---")
    st.markdown("#### 🩺 Patient Symptoms")
    st.markdown("*Check all that apply:*")
    
    symptom_frequent_urination = st.checkbox("Frequent urination (Polyuria)", help="Increased urination, especially at night")
    symptom_excessive_thirst = st.checkbox("Excessive thirst (Polydipsia)", help="Feeling very thirsty all the time")
    symptom_extreme_hunger = st.checkbox("Extreme hunger (Polyphagia)", help="Feeling hungier than usual")
    symptom_unusual_weight_loss = st.checkbox("Unusual weight loss", help="Losing weight without trying")
    symptom_fatigue = st.checkbox("Fatigue", help="Feeling tired and weak")
    symptom_blurred_vision = st.checkbox("Blurred vision", help="Vision becomes blurry or hazy")
    symptom_slow_healing = st.checkbox("Slow healing wounds", help="Cuts and sores take longer to heal")
    symptom_numbness = st.checkbox("Numbness/tingling", help="Numbness or tingling in hands or feet")
    
    # Collect symptoms
    symptoms = []
    if symptom_frequent_urination:
        symptoms.append("Frequent urination")
    if symptom_excessive_thirst:
        symptoms.append("Excessive thirst")
    if symptom_extreme_hunger:
        symptoms.append("Extreme hunger")
    if symptom_unusual_weight_loss:
        symptoms.append("Unusual weight loss")
    if symptom_fatigue:
        symptoms.append("Fatigue")
    if symptom_blurred_vision:
        symptoms.append("Blurred vision")
    if symptom_slow_healing:
        symptoms.append("Slow healing wounds")
    if symptom_numbness:
        symptoms.append("Numbness/tingling")
    
    # Input Validation Warnings
    validation_warnings = []
    
    if bmi > 30:
        validation_warnings.append("⚠️ BMI indicates obesity (BMI > 30)")
    elif bmi > 25:
        validation_warnings.append("⚠️ BMI indicates overweight (BMI > 25)")
    
    if hba1c_level > 6.5:
        validation_warnings.append("⚠️ HbA1c level indicates possible diabetes (≥6.5%)")
    elif hba1c_level > 5.7:
        validation_warnings.append("⚠️ HbA1c level indicates prediabetes (5.7-6.4%)")
    
    if blood_glucose_level > 126:
        validation_warnings.append("⚠️ Blood glucose indicates possible diabetes (>126 mg/dL fasting)")
    elif blood_glucose_level > 100:
        validation_warnings.append("⚠️ Blood glucose indicates prediabetes (100-125 mg/dL fasting)")
    
    if age > 45:
        validation_warnings.append("ℹ️ Age > 45 increases diabetes risk")
    
    if hypertension_value == 1:
        validation_warnings.append("⚠️ Hypertension is a known risk factor")
    
    if heart_disease_value == 1:
        validation_warnings.append("⚠️ Heart disease increases diabetes risk")
    
    if smoking_value in [2, 3]:  # current or former smoker
        validation_warnings.append("⚠️ Smoking history increases diabetes risk")
    
    if validation_warnings:
        st.markdown("---")
        st.markdown("#### ⚡ Health Indicators Alert")
        for warning in validation_warnings:
            st.markdown(f"- {warning}")
    
    # Submit button
    submit_button = st.form_submit_button("🔬 Predict Risk")

# Main content area
st.markdown("---")

# Prediction section
if submit_button:
    # Collect inputs in correct order
    input_data = np.array([[
        gender_value,
        age,
        hypertension_value,
        heart_disease_value,
        smoking_value,
        bmi,
        hba1c_level,
        blood_glucose_level
    ]])
    
    # Apply scaler
    input_scaled = scaler.transform(input_data)
    
    # Get probability prediction
    proba = model.predict_proba(input_scaled)[0][1]
    risk_percentage = proba * 100
    
    # Display results in columns
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 📊 Prediction Results")
        st.markdown(f"""
        <div class="prediction-card">
            <p style="font-size: 16px; color: #6b7280; margin-bottom: 5px;">Diabetes Risk Probability</p>
            <p style="font-size: 48px; font-weight: 700; color: #1e40af; margin: 10px 0;">{risk_percentage:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Risk Category
        if risk_percentage <= 30:
            risk_category = "Low Risk"
            risk_class = "risk-low"
        elif risk_percentage <= 70:
            risk_category = "Moderate Risk"
            risk_class = "risk-moderate"
        else:
            risk_category = "High Risk"
            risk_class = "risk-high"
        
        st.markdown(f'<div class="{risk_class}">⚠️ {risk_category}</div>', unsafe_allow_html=True)
    
    with col2:
        # Patient summary
        st.markdown("### 📝 Patient Summary")
        st.markdown(f"""
        <div class="prediction-card">
            <table style="width: 100%;">
                <tr><td><strong>Gender:</strong></td><td>{gender}</td></tr>
                <tr><td><strong>Age:</strong></td><td>{age} years</td></tr>
                <tr><td><strong>Hypertension:</strong></td><td>{hypertension}</td></tr>
                <tr><td><strong>Heart Disease:</strong></td><td>{heart_disease}</td></tr>
                <tr><td><strong>Smoking History:</strong></td><td>{smoking_history}</td></tr>
                <tr><td><strong>BMI:</strong></td><td>{bmi:.1f}</td></tr>
                <tr><td><strong>HbA1c Level:</strong></td><td>{hba1c_level:.1f}%</td></tr>
                <tr><td><strong>Blood Glucose:</strong></td><td>{blood_glucose_level} mg/dL</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
        
        # Symptoms Display
        if symptoms:
            st.markdown("### 🩺 Reported Symptoms")
            symptoms_html = '<div class="prediction-card"><ul style="margin: 0; padding-left: 20px;">'
            for symptom in symptoms:
                symptoms_html += f'<li style="margin: 5px 0;">{symptom}</li>'
            symptoms_html += '</ul></div>'
            st.markdown(symptoms_html, unsafe_allow_html=True)
    
    # Immediate Risks Section
    st.markdown("---")
    st.markdown("### ⚠️ Immediate Risks & Recommendations")
    
    # Build risk assessments
    immediate_risks = []
    recommendations = []
    
    # Blood glucose based risks
    if blood_glucose_level > 250:
        immediate_risks.append("🔴 **Critical: Very High Blood Glucose** - Risk of Diabetic Ketoacidosis (DKA)")
        recommendations.append("Seek immediate medical attention. This requires urgent care.")
    elif blood_glucose_level > 200:
        immediate_risks.append("🟠 **High Blood Glucose** - Significant hyperglycemia")
        recommendations.append("Contact healthcare provider within 24 hours. Monitor blood glucose closely.")
    elif blood_glucose_level > 140:
        immediate_risks.append("🟡 **Elevated Blood Glucose** - Above normal range")
        recommendations.append("Schedule appointment with healthcare provider. Increase physical activity.")
    
    # HbA1c based risks
    if hba1c_level > 9.0:
        immediate_risks.append("🔴 **Critical: Very High HbA1c** - Poor long-term glucose control")
        recommendations.append("Urgent medical consultation required. Treatment adjustment needed.")
    elif hba1c_level > 8.0:
        immediate_risks.append("🟠 **High HbA1c** - Indicates diabetes not well controlled")
        recommendations.append("Schedule medical appointment within 1 week. Review medication adherence.")
    
    # BMI based risks
    if bmi > 35:
        immediate_risks.append("🟠 **High BMI** - Class II Obesity")
        recommendations.append("Consider consulting a nutritionist and increasing physical activity.")
    elif bmi > 30:
        immediate_risks.append("🟡 **Elevated BMI** - Class I Obesity")
        recommendations.append("Weight management program recommended. Aim for 5-10% weight loss.")
    
    # Risk category based recommendations
    if risk_percentage > 70:
        immediate_risks.append("🔴 **High Diabetes Risk** - Significant probability of diabetes")
        recommendations.append("Comprehensive diabetes screening recommended. Discuss preventive measures with healthcare provider.")
    elif risk_percentage > 30:
        immediate_risks.append("🟠 **Moderate Diabetes Risk** - Elevated probability")
        recommendations.append("Lifestyle modifications recommended. Regular monitoring essential.")
    
    # Symptom-based risks
    if len(symptoms) >= 3:
        immediate_risks.append("🔴 **Multiple Symptoms Present** - Classic diabetes presentation")
        recommendations.append("High priority for medical evaluation. Request fasting glucose and HbA1c tests.")
    elif len(symptoms) >= 1:
        immediate_risks.append("🟠 **Symptoms Present** - May indicate existing diabetes")
        recommendations.append("Schedule medical evaluation. Consider blood glucose testing.")
    
    # Complication risks
    if hypertension_value == 1 and risk_percentage > 30:
        immediate_risks.append("🟠 **Hypertension + Diabetes Risk** - Cardiovascular complications")
        recommendations.append("Monitor blood pressure regularly. Reduce sodium intake. Cardiovascular assessment recommended.")
    
    if heart_disease_value == 1 and risk_percentage > 30:
        immediate_risks.append("🔴 **Heart Disease + Diabetes Risk** - High cardiovascular risk")
        recommendations.append("Cardiac specialist consultation recommended. Aggressive risk factor management needed.")
    
    # Display risks in columns
    if immediate_risks:
        risk_col1, risk_col2 = st.columns(2)
        
        with risk_col1:
            st.markdown("#### 🚨 Identified Risks")
            for risk in immediate_risks:
                st.markdown(f"- {risk}")
        
        with risk_col2:
            st.markdown("#### 💊 Recommendations")
            for rec in recommendations:
                st.markdown(f"- {rec}")
    else:
        st.success("✅ No immediate health concerns identified based on current inputs.")
        st.markdown("""
        **General Health Recommendations:**
        - Maintain a healthy weight (BMI 18.5-24.9)
        - Exercise regularly (150 minutes/week)
        - Eat a balanced diet rich in vegetables
        - Regular health check-ups
        """)
    
    # SHAP Explainability Section
    st.markdown("---")
    st.markdown("### 🧠 AI Explainability (SHAP Analysis)")
    st.markdown("Understanding which factors contribute to the prediction")
    
    # Create TreeExplainer
    # Create TreeExplainer
    explainer = shap.TreeExplainer(model)

    # Use NEW SHAP API (IMPORTANT CHANGE)
    shap_values = explainer(input_scaled)

    # For binary classification → select class 1 (diabetes)
    shap_explanation = shap_values[0, :, 1]
    shap_explanation.feature_names = FEATURE_NAMES
    # Create waterfall plot
    fig = plt.figure(figsize=(12, 6))
    shap.plots.waterfall(shap_explanation, max_display=10, show=False)

    st.pyplot(fig)

   
    
    # Display top 3 contributing features
    st.markdown("### 🔍 Top Contributing Features")
    
    # Get feature contributions
    # Get SHAP values for first patient (class 1 - diabetes)
    shap_values_single = shap_values[0, :, 1].values

    feature_contributions = list(zip(FEATURE_NAMES, shap_values_single))
    feature_contributions_sorted = sorted(feature_contributions, key=lambda x: abs(x[1]), reverse=True)

    # Display top 3 features
    top_3_features = feature_contributions_sorted[:3]
    
    cols = st.columns(3)
    
    for idx, (feature, contribution) in enumerate(top_3_features):
        with cols[idx]:
            # Determine if increased or decreased risk
            if contribution > 0:
                impact = "⬆️ Increases"
                impact_color = "#dc2626"
                impact_text = "risk"
            else:
                impact = "⬇️ Decreases"
                impact_color = "#059669"
                impact_text = "risk"
            
            # Create display name
            display_name = feature.replace('_', ' ').title()
            
            st.markdown(f"""
            <div style="
                background-color: #f8f9fa;
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid {impact_color};
                margin-bottom: 10px;
            ">
                <p style="font-size: 14px; color: #6b7280; margin: 0;">Rank {idx + 1}</p>
                <p style="font-size: 18px; font-weight: 600; color: #1f2937; margin: 5px 0;">{display_name}</p>
                <p style="font-size: 14px; color: {impact_color}; margin: 0;">{impact} {impact_text}</p>
                <p style="font-size: 12px; color: #9ca3af; margin: 5px 0 0 0;">Contribution: {abs(contribution):.4f}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Feature importance bar chart
    st.markdown("### 📈 Feature Importance Overview")
    
    # Create horizontal bar chart
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    # Sort by absolute value
    sorted_idx = np.argsort(np.abs(shap_values_single))

    sorted_features = [FEATURE_NAMES[i] for i in sorted_idx]
    sorted_values = [shap_values_single[i] for i in sorted_idx]

    
    # Color based on positive/negative
    colors = ['#dc2626' if v > 0 else '#059669' for v in sorted_values]
    
    # Create bar chart
    ax2.barh(range(len(sorted_features)), sorted_values, color=colors, alpha=0.7)
    ax2.set_yticks(range(len(sorted_features)))
    ax2.set_yticklabels([f.replace('_', ' ').title() for f in sorted_features])
    ax2.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12)
    ax2.set_title('Feature Contributions to Diabetes Risk Prediction', fontsize=14, fontweight='600')
    ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#dc2626', alpha=0.7, label='Increases Risk'),
        Patch(facecolor='#059669', alpha=0.7, label='Decreases Risk')
    ]
    ax2.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

else:
    # Show welcome message when no prediction made
    st.markdown("""
    ### 👋 Welcome to the Diabetes Risk Prediction System
    
    This application uses machine learning to predict diabetes risk and provides 
    **explainable AI** insights using SHAP (SHapley Additive exPlanations).
    
    **How to use:**
    1. Fill in the patient information in the sidebar
    2. Click "Predict Risk" button
    3. View the risk assessment and AI explanations
    
    **Features:**
    - 📊 Instant risk probability calculation
    - 🧠 SHAP-based feature importance
    - 💡 Understand what factors drive the prediction
    - 🎨 Clean, professional medical interface
    
    ---
    
    *Note: This is a screening tool and should not replace professional medical advice.*
    """)
    
    # Show feature information in a clean table
    st.markdown("### 📌 Input Features Information")
    
    feature_info = pd.DataFrame({
        'Feature': ['Gender', 'Age', 'Hypertension', 'Heart Disease', 
                   'Smoking History', 'BMI', 'HbA1c Level', 'Blood Glucose Level'],
        'Description': [
            'Patient gender (Female/Male)',
            'Patient age in years',
            'High blood pressure condition',
            'Heart disease history',
            'Smoking behavior history',
            'Body Mass Index (weight/height²)',
            'Glycated hemoglobin (3-month average blood sugar)',
            'Current blood glucose level (mg/dL)'
        ],
        'Range/Options': [
            'Female (0), Male (1)',
            '0-120 years',
            'No (0), Yes (1)',
            'No (0), Yes (1)',
            'never=0, No Info=1, current=2, former=3, ever=4, not current=5',
            '10.0-50.0 (typical)',
            '4.0-10.0% (typical)',
            '70-200 mg/dL (typical)'
        ]
    })
    
    st.table(feature_info)

# Footer
st.markdown("---")
st.markdown("""
<footer style="text-align: center; color: #6b7280; padding: 20px;">
    <p>🏥 Diabetes Risk Prediction System | Powered by RandomForest & SHAP</p>
    <p style="font-size: 12px;">For educational and screening purposes only. Consult healthcare professionals for medical advice.</p>
</footer>
""", unsafe_allow_html=True)
