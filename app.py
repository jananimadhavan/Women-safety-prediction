from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load dataset
df = pd.read_csv("safety.csv")

# Convert time to category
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

# Create target variable
df['Is_Safe'] = df['Location Type'].apply(lambda x: 1 if x == 'Safe Zone' else 0)
df['Time'] = df['Time'].apply(time_to_category)

# Final list of features to use
features = [
    'Panic Button Activation',
    'Incident Type',
    'Response Time (minutes)',
    'Emergency Contact Status',
    'Response Outcome',
    'Age',
    'Day',
    'Time',
    'Device Type'
]

X = df[features]
y = df['Is_Safe']

# Encode categorical columns
label_encoders = {}
for col in X.select_dtypes(include='object').columns:
    le = LabelEncoder()
    all_values = list(X[col].unique())

    # Add fallback values for safe prediction
    known_extras = {
        "Incident Type": ["Other"],
        "Emergency Contact Status": ["Not Notified"],
        "Response Outcome": ["In Progress", "Unresolved", "Resolved"],
        "Time": ["Morning", "Afternoon", "Evening", "Night"],
        "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "Device Type": ["Mobile", "Smartwatch", "Feature Phone", "Wearable Tracker"]
    }

    for extra in known_extras.get(col, []):
        if extra not in all_values:
            all_values.append(extra)

    le.fit(all_values)
    X[col] = le.transform(X[col])
    label_encoders[col] = le

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Routes
@app.route("/", methods=["GET"])
def home():
    return render_template("model.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    prediction = None
    try:
        # Get values from form
        panic = request.form["panic"]
        incident = request.form["incident"]
        response_time = int(request.form["response_time"])
        contact = request.form["contact"]
        outcome = request.form["outcome"]
        age = int(request.form["age"])
        day = request.form["day"]
        time = request.form["time"]
        device = request.form["device"]

        # Encode inputs
        input_data = {
            "Panic Button Activation": label_encoders["Panic Button Activation"].transform([panic])[0],
            "Incident Type": label_encoders["Incident Type"].transform([incident])[0],
            "Response Time (minutes)": response_time,
            "Emergency Contact Status": label_encoders["Emergency Contact Status"].transform([contact])[0],
            "Response Outcome": label_encoders["Response Outcome"].transform([outcome])[0],
            "Age": age,
            "Day": label_encoders["Day"].transform([day])[0],
            "Time": label_encoders["Time"].transform([time])[0],
            "Device Type": label_encoders["Device Type"].transform([device])[0],
        }

        input_df = pd.DataFrame([input_data])
        result = model.predict(input_df)[0]
        prediction = "✅ Person is likely SAFE" if result == 1 else "⚠️ Person is likely UNSAFE"

    except Exception as e:
        prediction = f"Error: {str(e)}"

    return render_template("model.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
