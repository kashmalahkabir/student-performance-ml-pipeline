import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI()
model = joblib.load("student_model.joblib")


@app.get("/")
def home():
    return {"message": "Student grade predictor is running"}


@app.post("/predict")
def predict(student: dict):
    row = pd.DataFrame([student])
    grade = model.predict(row)[0]
    return {"predicted_G3": round(float(grade), 2)}