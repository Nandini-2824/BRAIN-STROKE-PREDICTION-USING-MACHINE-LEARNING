from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import joblib

app = Flask(__name__)
app.secret_key = "secret123"

# Load the stroke prediction model (Your code, unchanged)
stroke_model = joblib.load("model.joblib")

def predict_stroke(single_input):
    input_df = pd.DataFrame([single_input])
    encoded_cols, numeric_cols = stroke_model["encoded_cols"], stroke_model["numeric_cols"]
    preprocessor = stroke_model["preprocessor"]
    input_df[encoded_cols] = preprocessor.transform(input_df)
    X = input_df[numeric_cols + encoded_cols]
    prediction_prob = stroke_model['model'].predict_proba(X)[0][1] * 100  # Stroke probability as percentage
    
    if prediction_prob < 30:
        risk_level = "Low"
    elif 30 <= prediction_prob < 70:
        risk_level = "Moderate"
    else:
        risk_level = "High"
    
    # Return the float percentage (e.g., 1.42) and the string label
    return round(prediction_prob, 2), risk_level

@app.route("/")
def main():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == "demo@stroke.com" and password == "demo123":
            session["user"] = username
            return redirect(url_for("homepage"))
        else:
            error = "Invalid Username or Password"
            return render_template("login.html", error=error)
    return render_template("login.html")

@app.route("/homepage")
def homepage():
    if "user" in session:
        return render_template("homepage.html", user=session["user"])
    else:
        return redirect(url_for("login"))
    
@app.route("/assessment")
def assessment():
    return redirect(url_for("index"))

@app.route("/index", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # --- 1. GET FORM DATA (Your code, unchanged) ---
        name = request.form["name"]
        age = int(request.form["age"])
        gender = request.form["gender"]
        avg_glucose_level = float(request.form["avg_glucose_level"])
        bmi = float(request.form["bmi"])
        hypertension = int(request.form["hypertension"])
        heart_disease = int(request.form["heart_disease"])
        smoking_status = request.form["smoking_status"]
        ever_married = request.form["ever_married"]
        work_type = request.form["work_type"]
        Residence_type = request.form["Residence_type"]
        
        # --- 2. CREATE INPUT DICT (Your code, unchanged) ---
        single_input = {
            "age": age,
            "gender": gender,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "smoking_status": smoking_status,
            "ever_married": ever_married,
            "work_type": work_type,
            "Residence_type": Residence_type
        }
        
        # --- 3. GET PREDICTION (Your code, unchanged) ---
        prediction_prob, risk_level = predict_stroke(single_input)
        
        # --- 4. NEW: GET ENGAGING DATA ---
        gauge_data = get_gauge_data(risk_level)
        key_factors = analyze_risk_factors(single_input)
        comparison = get_comparison_data(prediction_prob, age)
        recommendation = get_recommendations(key_factors) # Uses new dynamic function
        
        # --- 5. NEW: RENDER NEW TEMPLATE ---
        # We pass the new data structures to the new result.html
        return render_template("result.html", 
                               name=name,
                               prediction=prediction_prob,
                               gauge=gauge_data,
                               factors=key_factors,
                               comparison=comparison,
                               recommendation=recommendation)
                               
    return render_template("index.html")

# --- NEW: HELPER FUNCTIONS FOR ATTRACTIVE RESULTS ---

def get_gauge_data(risk_level):
    """Returns a dict with label and color for the gauge."""
    if risk_level == "Low":
        return {'label': 'Low Risk', 'color': '#5cb85c'} # Green
    elif risk_level == "Moderate":
        return {'label': 'Moderate Risk', 'color': '#f0ad4e'} # Orange
    else:
        return {'label': 'High Risk', 'color': '#d9534f'} # Red

def analyze_risk_factors(data):
    """Creates the 'Risk Breakdown' list from the user's input dict."""
    factors = []
    
    # Analyze Age
    if data['age'] > 55:
        factors.append({'name': 'Age', 'value': f"{data['age']} years", 'risk': 'High'})
    elif data['age'] < 40:
        factors.append({'name': 'Age', 'value': f"{data['age']} years", 'risk': 'Low'})
    else:
        factors.append({'name': 'Age', 'value': f"{data['age']} years", 'risk': 'Medium'})

    # Analyze Hypertension
    if data['hypertension'] == 1:
        factors.append({'name': 'Hypertension', 'value': 'Yes', 'risk': 'High'})
    else:
        factors.append({'name': 'Hypertension', 'value': 'No', 'risk': 'Low'})
        
    # Analyze Heart Disease
    if data['heart_disease'] == 1:
        factors.append({'name': 'Heart Disease', 'value': 'Yes', 'risk': 'High'})
    else:
        factors.append({'name': 'Heart Disease', 'value': 'No', 'risk': 'Low'})

    # Analyze BMI
    if data['bmi'] > 30:
        factors.append({'name': 'BMI', 'value': f"{data['bmi']} (Obese)", 'risk': 'High'})
    elif data['bmi'] > 25:
        factors.append({'name': 'BMI', 'value': f"{data['bmi']} (Overweight)", 'risk': 'Medium'})
    else:
        factors.append({'name': 'BMI', 'value': f"{data['bmi']} (Healthy)", 'risk': 'Low'})

    # Analyze Glucose
    if data['avg_glucose_level'] > 125:
        factors.append({'name': 'Average Glucose', 'value': f"{data['avg_glucose_level']} (High)", 'risk': 'High'})
    elif data['avg_glucose_level'] > 100:
        factors.append({'name': 'Average Glucose', 'value': f"{data['avg_glucose_level']} (Elevated)", 'risk': 'Medium'})
    else:
        factors.append({'name': 'Average Glucose', 'value': f"{data['avg_glucose_level']} (Normal)", 'risk': 'Low'})

    # Analyze Smoking
    if data['smoking_status'] == 'smokes':
        factors.append({'name': 'Smoking Status', 'value': 'Smokes', 'risk': 'High'})
    elif data['smoking_status'] == 'formerly smoked':
        factors.append({'name': 'Smoking Status', 'value': 'Formerly Smoked', 'risk': 'Medium'})
    else:
        factors.append({'name': 'Smoking Status', 'value': 'Never Smoked', 'risk': 'Low'})
        
    return factors

def get_comparison_data(percent, age):
    """Creates the 'Comparison Data' string."""
    # This is a simplified example. You would use real statistics here.
    age_group_avg = 3.5 if age < 40 else (8.0 if age < 60 else 15.0)
    
    if percent < age_group_avg:
        return f"Your risk is <strong>lower</strong> than the {age_group_avg}% average for your age group."
    else:
        return f"Your risk is <strong>higher</strong> than the {age_group_avg}% average for your age group."

# NEW: Replaces your old get_recommendations function
def get_recommendations(factors):
    """Generates a dynamic recommendation based on high risk factors."""
    high_risk_factors = [f['name'] for f in factors if f['risk'] == 'High']
    
    if not high_risk_factors:
        return "Your risk factors are well-managed. Keep up the healthy lifestyle with a balanced diet and regular exercise!"
    else:
        # Join high risk factors for a dynamic message
        factors_str = " and ".join(high_risk_factors)
        return f"Your key areas for focus appear to be {factors_str}. Please consult with a doctor to discuss these risk factors and create a health plan."

if __name__ == "__main__":
    app.run(debug=True)