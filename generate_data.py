import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# --- Configuration ---
NUM_SAMPLES = 10000
DATA_DIR = 'data'
FILE_NAME = 'er_wait_times.csv'
np.random.seed(42) # for reproducibility

# Ensure the data directory exists
os.makedirs(DATA_DIR, exist_ok=True)
full_path = os.path.join(DATA_DIR, FILE_NAME)

# --- Feature Generation ---

# 1. Patient Age (Realistic distribution)
ages = np.random.normal(loc=40, scale=20, size=NUM_SAMPLES)
ages[ages < 0] = 0
ages[ages > 95] = 95
ages = np.round(ages).astype(int)

# 2. Severity Level (Triage Score: 1-5, 1 being most severe)
# More patients are usually in the middle severity levels
severity_weights = [0.10, 0.30, 0.40, 0.15, 0.05]
severity_levels = np.random.choice([1, 2, 3, 4, 5], size=NUM_SAMPLES, p=severity_weights)

# 3. Arrival Time (Generate a continuous date-time first)
start_date = datetime(2025, 1, 1)
time_deltas = [timedelta(minutes=np.random.randint(0, 525600)) for _ in range(NUM_SAMPLES)] # 1 year worth of minutes
arrival_datetimes = [start_date + dt for dt in time_deltas]

# Extract time-based features
arrival_time = [(dt.hour * 60 + dt.minute) for dt in arrival_datetimes] # Time of day in minutes (0-1439)
day_of_week = [dt.weekday() for dt in arrival_datetimes] # Monday=0, Sunday=6

# 4. Number of Patients Waiting & Doctors Available (Fluctuating based on time/day)
# Peak hours: 16:00 to 22:00 (index 960 to 1320)
is_peak_hour = np.array([1 if 960 <= t <= 1320 else 0 for t in arrival_time])

# Base load
num_waiting_patients = np.random.randint(5, 20, size=NUM_SAMPLES) + is_peak_hour * np.random.randint(5, 15, size=NUM_SAMPLES)
doctors_available = np.random.randint(6, 15, size=NUM_SAMPLES) - is_peak_hour * 2

# 5. Type of Emergency
emergency_types = ['Injury', 'Fever', 'Cardiac', 'Accident', 'Respiratory', 'Other']
type_of_emergency = np.random.choice(emergency_types, size=NUM_SAMPLES, p=[0.25, 0.20, 0.10, 0.15, 0.15, 0.15])

# 6. Past Average Wait Time (Simulated, generally higher when demand is high)
past_avg_wait_time = np.random.normal(loc=30, scale=10, size=NUM_SAMPLES)
past_avg_wait_time[past_avg_wait_time < 5] = 5
past_avg_wait_time = np.round(past_avg_wait_time).astype(int)

# --- Target Variable (Wait Time) Generation ---
# Wait time is a complex function of Severity, Waiting Patients, Doctors, and a random noise.
# Formula: wait_time ~ (High_Severity_Bonus + Num_Waiting * Base_Load) / Doctors_Available + Noise

# Base calculation (Higher severity means lower wait time because they are prioritized)
severity_factor = (5 - severity_levels) * 5 + 10 # 1 (most severe) gives factor 30, 5 gives 10

# Main driver
base_wait = (num_waiting_patients * 2 + severity_factor) / doctors_available

# Add peak hour and emergency type impact
peak_factor = is_peak_hour * 5
emergency_multiplier = np.select(
    [type_of_emergency == 'Cardiac', type_of_emergency == 'Accident', type_of_emergency == 'Fever'],
    [0.8, 1.2, 0.9],
    default=1.0
)

# Combine and add noise
wait_time_minutes = (base_wait * emergency_multiplier + peak_factor + np.random.normal(loc=0, scale=5, size=NUM_SAMPLES))
wait_time_minutes[wait_time_minutes < 1] = 1 # Minimum wait time of 1 minute
wait_time_minutes = np.round(wait_time_minutes, 2)

# --- Create DataFrame ---
data = pd.DataFrame({
    'age': ages,
    'severity_level': severity_levels,
    'arrival_time': arrival_time,
    'day_of_week': day_of_week,
    'num_waiting_patients': num_waiting_patients,
    'doctors_available': doctors_available,
    'type_of_emergency': type_of_emergency,
    'past_avg_wait_time': past_avg_wait_time,
    'wait_time_minutes': wait_time_minutes
})

# Save the dataset
data.to_csv(full_path, index=False)
print(f"✅ Dataset generated successfully with {NUM_SAMPLES} rows at: {full_path}")
print("\nFirst 5 rows:")
print(data.head())