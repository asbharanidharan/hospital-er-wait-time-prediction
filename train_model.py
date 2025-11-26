import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib # To save/load the model
import os

# --- Configuration ---
DATA_PATH = 'data/er_wait_times.csv'
MODEL_DIR = 'models'
MODEL_FILENAME = 'er_wait_model.pkl'

# --- 1. Load Data ---
def load_data(path):
    """Loads the dataset from the specified path."""
    try:
        df = pd.read_csv(path)
        print("Data loaded successfully.")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset not found at {path}. Please run the data generation script first.")
        return None

# --- 2. Define Preprocessing Steps ---
def create_preprocessor(df):
    """Creates a ColumnTransformer for preprocessing."""
    
    # Numerical Features to scale
    numerical_features = ['age', 'arrival_time', 'num_waiting_patients', 'doctors_available', 'past_avg_wait_time']
    
    # Categorical Features to One-Hot Encode
    categorical_features = ['day_of_week', 'type_of_emergency']
    
    # Ordinal Feature: Severity Level (We treat it as numerical since the order matters)
    # The feature `severity_level` (1-5) is left as is or standardized with numerical features.
    
    # Create the preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features + ['severity_level']), # Standardize all numerical/ordinal data
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features) # One-Hot Encode nominal data
        ],
        remainder='passthrough' # Keep other columns if any, though none are expected here
    )
    
    print("Preprocessing ColumnTransformer created.")
    return preprocessor

# --- 3. Model Training Function ---
def train_and_evaluate(df):
    """Splits data, creates pipeline, trains model, and evaluates."""
    
    # Separate features (X) and target (y)
    X = df.drop('wait_time_minutes', axis=1)
    y = df['wait_time_minutes']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
    
    # Get the preprocessor
    preprocessor = create_preprocessor(X)
    
    # Define the Model Pipeline
    # We'll start with Random Forest Regressor for good performance
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)) # Use n_jobs=-1 for speed
        # ('regressor', Ridge(alpha=1.0)) # A simpler linear option
    ])
    
    print("Starting model training...")
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # --- Evaluation ---
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print("\n--- Model Evaluation (Random Forest Regressor) ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes")
    print(f"Mean Absolute Error (MAE): {mae:.2f} minutes")
    
    # MAE is typically easier to interpret: the average error of our prediction is X minutes.
    print(f"Interpretation: The model's average prediction error is {mae:.2f} minutes.")
    
    return model

# --- 4. Save Model Function ---
def save_model(model, directory, filename):
    """Saves the trained model using joblib."""
    os.makedirs(directory, exist_ok=True)
    full_path = os.path.join(directory, filename)
    joblib.dump(model, full_path)
    print(f"\n✅ Model saved successfully to: {full_path}")

# --- Main Execution Block ---
if __name__ == '__main__':
    # 1. Load Data
    data_df = load_data(DATA_PATH)
    
    if data_df is not None:
        # 2. Train and Evaluate
        trained_model = train_and_evaluate(data_df)
        
        # 3. Save Model
        save_model(trained_model, MODEL_DIR, MODEL_FILENAME)