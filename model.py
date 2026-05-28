from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load dataset
df = pd.read_csv("safety.csv")
def time_to_category(time_str):
    try:
        hour = int(time_str.split(':')[0])
        if 5 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 21:
            return "Evening"
        else:
            return "Night"
    except:
        return "Unknown"
    
# Create binary target
df['Is_Safe'] = df['Location Type'].apply(lambda x: 1 if x == 'Safe Zone' else 0)
df['Time'] = df['Time'].apply(time_to_category)

# Updated features (excluding Response Outcome)
features = [
    'Panic Button Activation',
    'Incident Type',
    'Response Time (minutes)',
    'Emergency Contact Status',
    'Age',
    'Day',
    'Time',
    'Device Type'
]
# Convert HH:MM to time category


X = df[features]
y = df['Is_Safe']

# Encode categorical features
label_encoders = {}
for col in X.select_dtypes(include='object').columns:
    le = LabelEncoder()
    all_values = list(X[col].unique())

    # Add known possible options to avoid unseen label errors
    if col == "Emergency Contact Status" and "Not Notified" not in all_values:
        all_values.append("Not Notified")
    if col == "Incident Type" and "Other" not in all_values:
        all_values.append("Other")

    le.fit(all_values)
    X[col] = le.transform(X[col])
    label_encoders[col] = le

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
import matplotlib.pyplot as plt

importances = model.feature_importances_
plt.barh(features, importances)
plt.title("Feature Importances")
plt.show()
