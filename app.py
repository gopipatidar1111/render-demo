from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the saved model (model.pkl) 
model_path = 'model.pkl'
if os.path.exists(model_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
else:
    model = None

@app.route('/')
def home():
    # Flask looks for this file in the /templates folder
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model file not found on server.', 'status': 'failed'})
    
    try:
        data = request.get_json()
        
        # Extract features matching the model's training: Age and EstimatedSalary
        age = float(data['Age'])
        salary = float(data['EstimatedSalary'])
        
        # Prepare input for scikit-learn model
        features = np.array([[age, salary]])
        prediction = model.predict(features)
        
        # Mapping numerical output to human-readable text
        # 1 = Purchased, 0 = Not Purchased
        result = "User likely to Purchase" if int(prediction[0]) == 1 else "User unlikely to Purchase"
        
        return jsonify({
            'prediction': result,
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'failed'})

if __name__ == '__main__':
    # Bind to PORT for Render deployment
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)