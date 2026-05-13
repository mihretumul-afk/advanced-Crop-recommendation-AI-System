import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from fpdf import FPDF
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="Optimal Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Forest Green Theme
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #f4fdf4;
    }
    
    /* Container Wrapper */
    .main .block-container {
        max-width: 100%;
    }
    
    /* Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: #2e7d32;
    }
    
    /* Sidebar headers and labels */
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] label {
        color: black !important;
    }
    
    /* Input field text inside sidebar */
    [data-testid="stSidebar"] input {
        color: black !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="input"] * {
        color: black !important;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #1b5e20 !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Primary Button */
    .stButton>button {
        background-color: #4caf50;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #388e3c;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        color: white;
    }
    
    /* Result Box */
    .result-box {
        background: linear-gradient(135deg, #81c784 0%, #4caf50 100%);
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-top: 20px;
        margin-bottom: 20px;
    }
    .result-text {
        font-size: 32px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 0;
    }
    
    /* Media Queries for Responsiveness */
    @media (max-width: 768px) {
        .stButton>button {
            width: 100% !important;
            display: block;
        }
        div[data-testid="stNumberInput"], 
        div[data-baseweb="input"], 
        input {
            width: 100% !important;
            display: block;
        }
    }
</style>
""", unsafe_allow_html=True)

def create_pdf(N, P, K, temp, humidity, ph, rainfall, prediction):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=15, style='B')
    pdf.cell(200, 10, txt="Advanced Optimal Crop Recommendation", ln=True, align='C')
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(200, 10, txt="Input Parameters:", ln=True, align='L')
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"- Nitrogen (N): {N}", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- Phosphorous (P): {P}", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- Potassium (K): {K}", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- Temperature: {temp} °C", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- Humidity: {humidity} %", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- pH Value: {ph}", ln=True, align='L')
    pdf.cell(200, 10, txt=f"- Rainfall: {rainfall} mm", ln=True, align='L')
    
    pdf.ln(10)
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="Final Recommendation:", ln=True, align='L')
    pdf.set_font("Arial", size=14)
    pdf.cell(200, 10, txt=f"The optimal crop is: {str(prediction).upper()}", ln=True, align='L')
    
    return pdf.output(dest='S').encode('latin-1')

@st.cache_resource
def load_model():
    try:
        model = joblib.load('model.joblib')
        scaler = joblib.load('scaler.joblib')
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model or scaler: {e}")
        return None, None

def main():
    st.title("🌱 Advanced Optimal Crop Recommendation System")
    st.markdown("Predict the best crop to cultivate based on soil and weather conditions.")
    
    model, scaler = load_model()
    
    if model is None or scaler is None:
        st.warning("Please run `train_model.py` to generate the model files before using the dashboard.")
        return

    # Sidebar inputs
    st.sidebar.header("Input Parameters")
    
    # Defining inputs
    N = st.sidebar.number_input("Nitrogen (N) content ratio in soil", min_value=0.0, max_value=200.0, value=50.0)
    P = st.sidebar.number_input("Phosphorous (P) content ratio in soil", min_value=0.0, max_value=200.0, value=50.0)
    K = st.sidebar.number_input("Potassium (K) content ratio in soil", min_value=0.0, max_value=200.0, value=50.0)
    temperature = st.sidebar.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0)
    humidity = st.sidebar.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=60.0)
    ph = st.sidebar.number_input("Soil pH value", min_value=0.0, max_value=14.0, value=6.5)
    rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=150.0)
    
    feature_names = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    if st.sidebar.button("Recommend Crop"):
        try:
            # Prepare input
            input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=feature_names)
            
            # Scale input
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            
            st.markdown(f"""
                <div class="result-box">
                    <p style="font-size: 18px; margin-bottom: 5px;">Recommended Crop:</p>
                    <p class="result-text">{prediction}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Generate PDF and provide download button
            pdf_bytes = create_pdf(N, P, K, temperature, humidity, ph, rainfall, prediction)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name="Crop_Recommendation_Report.pdf",
                mime="application/pdf"
            )
            
            # XAI: Feature Importance
            st.subheader("📊 Explainable AI (XAI): Feature Importance")
            st.markdown("This chart shows which factors most strongly influenced the model's decision.")
            
            importances = model.feature_importances_
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(x=importances, y=feature_names, hue=feature_names, palette="Greens_r", ax=ax, legend=False)
            ax.set_title("Random Forest Feature Importances", fontsize=16)
            ax.set_xlabel("Relative Importance", fontsize=12)
            ax.set_ylabel("Features", fontsize=12)
            
            # Make the plot background transparent
            fig.patch.set_alpha(0.0)
            ax.patch.set_alpha(0.0)
            
            st.pyplot(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

if __name__ == "__main__":
    main()
