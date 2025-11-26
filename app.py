import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt # New Import
import seaborn as sns # New Import

# --- Configuration ---
MODEL_PATH = 'models/er_wait_model.pkl'
DATA_PATH = 'data/er_wait_times.csv' # Added Data Path
PAGE_TITLE = "Hospital ER Wait Time Predictor 🏥"
PAGE_ICON = "⏱️"

# --- 1. Load Model & Data ---
@st.cache_resource 
def load_resources(model_path, data_path):
    """Loads the trained machine learning model and the raw data."""
    model = None
    data_df = None
    
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        st.error(f"Error: Model file not found at {model_path}. Please run train_model.py first.")
    
    try:
        data_df = pd.read_csv(data_path)
    except FileNotFoundError:
        st.error(f"Error: Data file not found at {data_path}. Please run generate_data.py first.")
    
    return model, data_df

# --- 2. Feature Engineering & Prediction Helper Functions (Unchanged) ---
def extract_time_features(current_datetime):
    """Extracts arrival_time (minutes since midnight) and day_of_week."""
    arrival_time_min = current_datetime.hour * 60 + current_datetime.minute
    day_of_week_int = current_datetime.weekday()
    return arrival_time_min, day_of_week_int

def predict_wait_time(model, input_data):
    """Makes a prediction using the loaded model."""
    features = ['age', 'severity_level', 'arrival_time', 'day_of_week', 
                'num_waiting_patients', 'doctors_available', 'type_of_emergency', 
                'past_avg_wait_time']
    data_df = pd.DataFrame([input_data], columns=features)
    prediction = model.predict(data_df)[0]
    return max(1.0, prediction)

# --- 3. Visualization Function (New) ---
def display_data_insights(df):
    """Generates and displays key EDA plots."""
    
    st.header("Data Insights (Training Data)")
    st.markdown("Visualizations explaining the relationships the model learned.")
    
    # Preprocessing for visualization (same logic as data_analysis.py)
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    df['day_name'] = df['day_of_week'].apply(lambda x: day_names[x])
    df['day_name'] = pd.Categorical(df['day_name'], categories=day_names, ordered=True)
    
    def get_time_block(minutes):
        if 960 <= minutes < 1320: return 'Peak Evening (4PM-10PM)'
        elif 480 <= minutes < 960: return 'Daytime (8AM-4PM)'
        else: return 'Off-Peak'
    df['time_block'] = df['arrival_time'].apply(get_time_block)

    col_a, col_b = st.columns(2)

    # Plot A: Impact of Triage Severity on Wait Time
    with col_a:
        st.subheader("1. Severity vs. Wait Time")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x='severity_level', y='wait_time_minutes', data=df, ax=ax, palette='Reds_r')
        ax.set_title('Wait Time Decreases with Severity (1=Highest Priority)')
        ax.set_xlabel('Triage Severity Level')
        ax.set_ylabel('Wait Time (Minutes)')
        st.pyplot(fig) # Display the plot in Streamlit

    # Plot B: Impact of Hospital Load on Wait Time
    with col_b:
        st.subheader("2. Load vs. Wait Time")
        # Use a scatter plot to show the relationship between waiting patients and wait time
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            x='num_waiting_patients', 
            y='wait_time_minutes', 
            data=df, 
            hue='time_block', # Color by time of day
            size='doctors_available', # Size marker by doctors available
            palette='viridis', 
            alpha=0.6,
            ax=ax
        )
        ax.set_title('Wait Time vs. Patients Waiting (Colored by Time)')
        ax.set_xlabel('Number of Patients Waiting')
        ax.set_ylabel('Wait Time (Minutes)')
        ax.legend(title='Time Block', loc='upper left', fontsize='small')
        st.pyplot(fig) # Display the plot in Streamlit
    
    st.markdown("---")


# --- 4. Streamlit App Layout ---
def main():
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
    st.title(PAGE_TITLE)
    st.markdown("A Machine Learning solution to predict Emergency Room (ER) patient wait times.")
    st.markdown("---")
    
    # Load Model and Data
    model, data_df = load_resources(MODEL_PATH, DATA_PATH)
    if model is None or data_df is None:
        return 

    # --- Data Insights Section ---
    with st.expander("Explore the Data Insights and Feature Relationships"):
        display_data_insights(data_df.copy()) # Pass a copy to prevent Streamlit warnings


    st.header("Patient & Hospital Status Input")
    
    # --- Input Fields (Unchanged Logic) ---
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Patient Details")
        age = st.slider("Patient Age (Years)", min_value=0, max_value=100, value=35)
        severity_level = st.select_slider(
            "Triage Severity Level (1=Highest Priority)",
            options=[1, 2, 3, 4, 5],
            value=3
        )
        emergency_type = st.selectbox(
            "Type of Emergency",
            options=['Injury', 'Fever', 'Cardiac', 'Accident', 'Respiratory', 'Other'],
            index=0
        )
    
    with col2:
        st.subheader("Current Hospital Load")
        num_waiting_patients = st.slider("Patients Already Waiting", min_value=0, max_value=50, value=15)
        doctors_available = st.slider("Doctors Available in ER", min_value=1, max_value=20, value=10)
        past_avg_wait_time = st.slider("Past 30-Day Avg Wait Time (min)", min_value=5, max_value=60, value=30)
    
    with col3:
        st.subheader("Arrival Time")
        sim_datetime = st.date_input("Arrival Date", datetime.now())
        sim_time = st.time_input("Arrival Time", datetime.now().time())
        current_datetime = datetime.combine(sim_datetime, sim_time)
        arrival_time_min, day_of_week_int = extract_time_features(current_datetime)
        st.markdown(f"**Day of Week:** {current_datetime.strftime('%A')}")
        st.markdown(f"*(Time features extracted for model)*")

    st.markdown("---")
    
    # --- Prediction Button and Output (Unchanged Logic) ---
    if st.button("Predict Wait Time", type="primary", use_container_width=True):
        
        input_data = {
            'age': age,
            'severity_level': severity_level,
            'arrival_time': arrival_time_min,
            'day_of_week': day_of_week_int,
            'num_waiting_patients': num_waiting_patients,
            'doctors_available': doctors_available,
            'type_of_emergency': emergency_type,
            'past_avg_wait_time': past_avg_wait_time
        }
        
        predicted_wait = predict_wait_time(model, input_data)
        
        st.success("### Estimated Wait Time")
        st.markdown(f"""
            <div style="background-color: #e0f7fa; padding: 20px; border-radius: 10px; text-align: center;">
                <h1 style="color: #00796b; margin: 0px;">{predicted_wait:.1f} minutes</h1>
            </div>
            <br>
            <p><i>Note: This is an estimated time based on current resource load and patient profile.</i></p>
        """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()