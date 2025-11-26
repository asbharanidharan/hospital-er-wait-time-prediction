import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Configuration ---
DATA_PATH = 'data/er_wait_times.csv'

# --- 1. Load Data ---
def load_data(path):
    """Loads the dataset."""
    try:
        df = pd.read_csv(path)
        print("Data loaded successfully for analysis.")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset not found at {path}.")
        return None

# --- 2. Data Cleaning & Feature Preparation ---
def prepare_data_for_analysis(df):
    """Adds human-readable columns for plotting."""
    # Convert 'day_of_week' (0-6) to names
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    df['day_name'] = df['day_of_week'].apply(lambda x: day_names[x])

    # Convert 'arrival_time' (minutes, 0-1439) to a time block (e.g., 'Morning', 'Peak')
    def get_time_block(minutes):
        if 480 <= minutes < 720:  # 8:00 AM - 12:00 PM
            return 'Morning'
        elif 720 <= minutes < 960:  # 12:00 PM - 4:00 PM
            return 'Afternoon'
        elif 960 <= minutes < 1320:  # 4:00 PM - 10:00 PM (Peak)
            return 'Peak Evening'
        else:
            return 'Off-Peak Night'

    df['time_block'] = df['arrival_time'].apply(get_time_block)
    
    # Sort the categorical time_block for plotting order
    time_order = ['Off-Peak Night', 'Morning', 'Afternoon', 'Peak Evening']
    df['time_block'] = pd.Categorical(df['time_block'], categories=time_order, ordered=True)

    return df

# --- 3. Visualization Functions ---
def plot_distributions(df):
    """Plot the distribution of the target variable and key numerical features."""
    plt.figure(figsize=(15, 5))
    
    # Target Variable Distribution
    plt.subplot(1, 3, 1)
    sns.histplot(df['wait_time_minutes'], bins=30, kde=True)
    plt.title('Distribution of ER Wait Time (Minutes)')
    plt.xlabel('Wait Time (Minutes)')
    plt.ylabel('Count')

    # Distribution of Patients Waiting
    plt.subplot(1, 3, 2)
    sns.histplot(df['num_waiting_patients'], bins=20, kde=False)
    plt.title('Distribution of Patients Waiting')
    
    # Distribution of Doctors Available
    plt.subplot(1, 3, 3)
    sns.histplot(df['doctors_available'], bins=10, kde=False)
    plt.title('Distribution of Doctors Available')
    
    plt.tight_layout()
    plt.show()

def plot_categorical_vs_target(df):
    """Plot impact of categorical features on wait time."""
    plt.figure(figsize=(18, 5))
    
    # 1. Wait Time vs. Severity Level
    plt.subplot(1, 3, 1)
    sns.boxplot(x='severity_level', y='wait_time_minutes', data=df)
    plt.title('Wait Time by Triage Severity (1=Most Severe)')
    plt.xlabel('Severity Level')
    plt.ylabel('Wait Time (Minutes)')

    # 2. Wait Time vs. Day of Week
    plt.subplot(1, 3, 2)
    sns.boxplot(x='day_name', y='wait_time_minutes', data=df, order=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    plt.title('Wait Time by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Wait Time (Minutes)')
    
    # 3. Wait Time vs. Emergency Type
    plt.subplot(1, 3, 3)
    sns.boxplot(x='type_of_emergency', y='wait_time_minutes', data=df)
    plt.title('Wait Time by Type of Emergency')
    plt.xlabel('Emergency Type')
    plt.ylabel('Wait Time (Minutes)')
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    plt.show()

def plot_time_impact(df):
    """Plot the impact of arrival time block on wait time."""
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='time_block', y='wait_time_minutes', data=df, palette='viridis')
    plt.title('Wait Time by Time Block of Day')
    plt.xlabel('Time Block')
    plt.ylabel('Wait Time (Minutes)')
    plt.show()
    
# --- 4. Main Execution Block ---
if __name__ == '__main__':
    data_df = load_data(DATA_PATH)
    
    if data_df is not None:
        data_df = prepare_data_for_analysis(data_df)
        
        print("\nGenerating Plots...")
        
        # Plot 1: Distributions
        plot_distributions(data_df)
        
        # Plot 2: Categorical Impact
        plot_categorical_vs_target(data_df)
        
        # Plot 3: Time Impact
        plot_time_impact(data_df)
        
        print("\nAnalysis complete. Check the displayed windows for plots.")