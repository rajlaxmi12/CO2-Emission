# import streamlit as st
# import joblib
# import pandas as pd
# import numpy as np
# import seaborn as sns
# import matplotlib.pyplot as plt

# # Load Model & Data (Cached for speed)
# @st.cache_resource
# def load_data_and_model():
#     model = joblib.load("model.pkl")
#     # Load dataset for visualization purposes
#     df = pd.read_csv("FuelConsumptionCo2.csv")
#     return model, df

# try:
#     model, df = load_data_and_model()
# except:
#     st.error("Please run main.py first to generate model.pkl")
#     st.stop()

# st.set_page_config(page_title="CO2 Insight", page_icon="🌿", layout="wide")

# # Sidebar for Navigation
# st.sidebar.title("Navigation")
# app_mode = st.sidebar.radio("Go to", ["🔮 Prediction", "📊 Data Insights"])

# # --- MODE 1: PREDICTION ---
# if app_mode == "🔮 Prediction":
#     st.title("🚗 Real-time CO2 Estimator")
    
#     col1, col2, col3 = st.columns(3)
#     with col1:
#         engine = st.slider("Engine Size (L)", 1.0, 10.0, 3.5)
#     with col2:
#         cylinders = st.selectbox("Cylinders", [3, 4, 5, 6, 8, 10, 12])
#     with col3:
#         fuel = st.number_input("Fuel Cons. (L/100km)", 1.0, 50.0, 12.0)
        
#     if st.button("Predict Now"):
#         pred = model.predict([[engine, cylinders, fuel]])[0]
        
#         # Dynamic Color Result
#         color = "green" if pred < 250 else "red"
#         st.markdown(f"""
#             <div style='background-color:#1E1E1E; padding:20px; border-radius:10px; border-left: 5px solid {color};'>
#                 <h2 style='color:white; margin:0;'>Emission: {pred:.1f} g/km</h2>
#                 <p style='color:gray;'>{ '✅ Eco-Friendly' if pred < 250 else '⚠️ High Carbon Footprint' }</p>
#             </div>
#         """, unsafe_allow_html=True)

# # --- MODE 2: DATA INSIGHTS ---
# elif app_mode == "📊 Data Insights":
#     st.title("📈 Model & Data Analytics")
    
#     tab1, tab2 = st.tabs(["Dataset Overview", "Correlations"])
    
#     with tab1:
#         st.write("### Raw Data Sample")
#         st.dataframe(df.head(10))
        
#         st.write("### Engine Size Distribution")
#         fig, ax = plt.subplots()
#         sns.histplot(df['ENGINESIZE'], kde=True, color="skyblue", ax=ax)
#         st.pyplot(fig)

#     with tab2:
#         st.write("### What affects CO2 the most?")
#         # Simple correlation heatmap
#         numeric_df = df[['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB', 'CO2EMISSIONS']]
#         corr = numeric_df.corr()
        
#         fig, ax = plt.subplots()
#         sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
#         st.pyplot(fig)
#         st.caption("Notice how Fuel Consumption has the highest correlation (red) with CO2.")

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load Model & Data (Cached for speed)
@st.cache_resource
def load_data_and_model():
    # Ensure model.pkl and FuelConsumptionCo2.csv exist in the directory
    model = joblib.load("model.pkl")
    df = pd.read_csv("FuelConsumptionCo2.csv")
    return model, df

try:
    model, df = load_data_and_model()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.info("Please run your training script first to generate model.pkl")
    st.stop()

st.set_page_config(page_title="CO2 Insight", page_icon="🌿", layout="wide")

# Sidebar for Navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Go to", ["🔮 Prediction", "📊 Data Insights"])

# --- MODE 1: PREDICTION ---
if app_mode == "🔮 Prediction":
    st.title("🚗 Real-time CO2 Estimator")
    st.write("Enter the vehicle specifications below to estimate carbon emissions.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Slider is still great for Engine Size, but can be changed to number_input if preferred
        engine = st.slider("Engine Size (L)", 1.0, 10.0, 3.5)
        
    with col2:
        # CHANGED: Selectbox replaced with number_input for keyboard entry
        cylinders = st.number_input("Cylinders", min_value=2, max_value=16, value=4, step=1)
        
    with col3:
        # CHANGED: number_input allows direct typing by clicking the box
        fuel = st.number_input("Fuel Cons. (L/100km)", min_value=1.0, max_value=50.0, value=12.0, step=0.1)
        
    st.markdown("---")
    
    if st.button("Predict Now", use_container_width=True):
        # Format input for model prediction
        input_data = np.array([[engine, cylinders, fuel]])
        pred = model.predict(input_data)[0]
        
        # Dynamic Color Result based on emission levels
        color = "#2ECC71" if pred < 250 else "#E74C3C"
        status = '✅ Eco-Friendly' if pred < 250 else '⚠️ High Carbon Footprint'
        
        st.markdown(f"""
            <div style='background-color:#1E1E1E; padding:30px; border-radius:15px; border-left: 10px solid {color};'>
                <h1 style='color:white; margin:0;'>{pred:.1f} g/km</h1>
                <p style='color:{color}; font-size:20px; font-weight:bold;'>{status}</p>
            </div>
        """, unsafe_allow_html=True)

# --- MODE 2: DATA INSIGHTS ---
elif app_mode == "📊 Data Insights":
    st.title("📈 Model & Data Analytics")
    
    tab1, tab2 = st.tabs(["Dataset Overview", "Correlations"])
    
    with tab1:
        st.write("### Raw Data Sample")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.write("### Engine Size Distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df['ENGINESIZE'], kde=True, color="skyblue", ax=ax)
        st.pyplot(fig)

    with tab2:
        st.write("### Feature Correlations")
        # Filter for numeric columns relevant to the model
        numeric_cols = ['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB', 'CO2EMISSIONS']
        corr = df[numeric_cols].corr()
        
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        st.pyplot(fig)
        st.caption("A higher score (closer to 1.0) indicates a stronger impact on CO2 emissions.")