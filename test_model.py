import joblib

model = joblib.load("RF2_Model.pkl")

dp_mapping = {
    "Low": 0.2 , 
    "Medium" : 0.5 , 
    "High" : 1.0
}


Pregnancies = 0
Glucose = 80
BMI = 20
dp = "Low"
Age = 21

print("Prediction : " , model.predict([[Pregnancies , Glucose, BMI , dp_mapping[dp], Age]])[0])