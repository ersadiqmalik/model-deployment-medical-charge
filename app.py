from flask import Flask, render_template, request
import joblib
import numpy as np
from xgboost import XGBRegressor
import sklearn as skl
import pandas as pd
import json
from flask import jsonify

app = Flask(__name__)


model = joblib.load(open("medical_cost_model.pkl", "rb"))
xgb_model = joblib.load("xgb_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
       age = float(request.form['age'])
       bmi = float(request.form['bmi'])
       children = int(request.form['children'])
       sex = request.form['sex']           
       smoker = request.form['smoker']     
       region = request.form['region'] 

    
       input_data = pd.DataFrame({
            'age': [age],
            'bmi': [bmi],
            'children': [children],
            'sex': [sex],
            'smoker': [smoker],
            'region': [region]
        }) 
    
       
       prediction = xgb_model.predict(input_data)[0]
    
       prediction = model.predict(input_data)[0]


       return render_template('index.html', prediction_text=f"Estimated Charges: ${prediction:.2f}")
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()  # Receive JSON input
        
        # Convert JSON to DataFrame
        input_data = pd.DataFrame([data])

        # Predict using model
        prediction = model.predict(input_data)[0]

        # Return JSON response
        return jsonify({
            'estimated_charges': round(float(prediction), 2),
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'}), 400




if __name__ == "__main__":
    app.run(debug=True)
