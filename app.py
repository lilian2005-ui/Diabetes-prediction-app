from flask import Flask , render_template , request
import numpy as np
import joblib 

app = Flask(__name__)

# Load model
model = joblib.load("RF2_Model.pkl")

# mapping for DiabetesPedigreeFunction (Family history)
dp_mapping = {
    "Low": 0.2 , 
    "Medium" : 0.5 , 
    "High" : 1.0
}

@app.route("/")

def home():
    return render_template("index.html")

@app.route("/predict" , methods = ["POST"])
def predict():
    Pregnancies = float(request.form["Pregnancies"])             
    Glucose     = float(request.form["Glucose"])           
    BMI         = float(request.form["BMI"])   
    dp          = dp_mapping[request.form["dp"]]
    Age         = float(request.form["Age"])

    input_data = np.array([[Pregnancies , Glucose , BMI ,dp , Age ]])
    
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "High Risk of Diabetes"
    else :
        result = "Low Risk of Diabetes"
    
    return render_template("index.html" , prediction_text = result)

if __name__ == "__main__":
    app.run(debug = True)