import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. Load the Data
# ==========================================
# We assume the file is in the same folder
try:
    df = pd.read_csv("FuelConsumptionCo2.csv")
    print("✅ Data loaded successfully!")
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print("❌ Error: 'FuelConsumptionCo2.csv' not found. Please ensure the dataset is in the 'co' folder.")
    exit()

# Let's look at the first few rows
print("\n--- First 5 rows ---")
print(df.head())

# ==========================================
# 2. Data Cleaning & Feature Selection
# ==========================================
# We only want useful numerical features for this model
# Features: Engine Size, Cylinders, Fuel Consumption (Combined)
# Target (what we predict): CO2 Emissions

cdf = df[['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB', 'CO2EMISSIONS']]

# Check for missing values and drop them if any
if cdf.isnull().sum().sum() > 0:
    cdf = cdf.dropna()

print("\n--- Selected Features ---")
print(cdf.head())

# ==========================================
# 3. Visualization (Optional but recommended)
# ==========================================
# This helps us see the relationship between Engine Size and CO2
# 
plt.figure(figsize=(8, 5))
sns.scatterplot(x='ENGINESIZE', y='CO2EMISSIONS', data=cdf, color='blue')
plt.title("Engine Size vs CO2 Emissions")
plt.xlabel("Engine Size (L)")
plt.ylabel("CO2 Emissions")
plt.show()

# ==========================================
# 4. Split Data (Train vs Test)
# ==========================================
X = cdf[['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB']]  # Inputs
y = cdf['CO2EMISSIONS']  # Output (Target)

# 80% of data for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# ==========================================
# 5. Build & Train the Model
# ==========================================
# We will use Linear Regression first (Simple and fast)
print("\n🤖 Training Linear Regression Model...")
model = LinearRegression()
model.fit(X_train, y_train)

# NOTE: If you want higher accuracy, uncomment the lines below to use Random Forest:
# model = RandomForestRegressor(n_estimators=100)
# model.fit(X_train, y_train)

print("✅ Model Trained!")

# ==========================================
# 6. Evaluation
# ==========================================
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred):.2f}")
print(f"R2 Score (Accuracy): {r2_score(y_test, y_pred):.2f}")

# ==========================================
# 7. Testing on New Data
# ==========================================
print("\n--- Testing on a Hypothetical Car ---")
# Example car: 3.5L Engine, 6 Cylinders, 11.2 L/100km Fuel Consumption
new_car_features = np.array([[3.5, 6, 11.2]])
prediction = model.predict(new_car_features)
print(f"Predicted CO2 Emission: {prediction[0]:.2f} g/km")


joblib.dump(model, "model.pkl") 
print("✅ Model saved as 'model.pkl'")