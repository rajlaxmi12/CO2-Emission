from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()
model = joblib.load("model.pkl")

# Define the data structure
class CarData(BaseModel):
    engine_size: float
    cylinders: int
    fuel_consumption: float

@app.post("/predict")
def predict(data: CarData):
    features = np.array([[data.engine_size, data.cylinders, data.fuel_consumption]])
    prediction = model.predict(features)[0]
    return {"predicted_co2": prediction}

# Run with: uvicorn api:app --reload