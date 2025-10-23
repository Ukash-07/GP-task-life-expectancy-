import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- 1. DATA LOADING AND PREPROCESSING FUNCTION ---
@st.cache_data
def load_and_preprocess_data(file_path):
    """Loads, cleans, and prepares the data for training."""
    # 1. Load Data
    df = pd.read_csv("Life Expectancy Data.csv")

    # 2. Clean Column Names (Remove leading/trailing spaces and collapse internal whitespace)
    # This fixes columns like " thinness  1-19 years" (double spaces) becoming "thinness 1-19 years"
    df.columns = df.columns.str.strip()
    # Collapse any internal runs of whitespace to a single space
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True)

    # 3. Handle Missing Values
    # Impute missing 'Life expectancy' rows by dropping them
    df.dropna(subset=['Life expectancy'], inplace=True)
    
    # Impute remaining missing numerical values with the mean of the column
    numerical_cols = df.select_dtypes(include=np.number).columns
    for col in numerical_cols:
        df[col].fillna(df[col].mean(), inplace=True)
    
    # Impute 'Hepatitis B' and 'Polio' (which might be missing in a different pattern)
    # The snippet indicated these have missing values [cite: 5]
    # Only attempt to fill columns that actually exist in the DataFrame to avoid KeyError
    for col in ['Hepatitis B', 'Polio', 'Diphtheria', 'Total expenditure', 'Alcohol', 'GDP', 'Population', 'thinness 1-19 years', 'thinness 5-9 years', 'Income composition of resources', 'Schooling', 'Adult Mortality']:
        if col in df.columns:
            df[col].fillna(df[col].mean(), inplace=True)
    
    # 4. Feature and Target Separation
    X = df.drop('Life expectancy', axis=1)
    y = df['Life expectancy']

    # 5. Handle Categorical Features ('Country' and 'Status')
    le_country = LabelEncoder()
    le_status = LabelEncoder()
    
    # Fit on all unique values in the training set
    X['Country_Encoded'] = le_country.fit_transform(X['Country'])
    X['Status_Encoded'] = le_status.fit_transform(X['Status'])
    
    X = X.drop(['Country', 'Status'], axis=1)
    
    # 6. Standardization/Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create a DataFrame for X_scaled (optional, but good for tracking)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    return X_scaled_df, y, le_country, le_status, scaler, X.columns.tolist()

# --- 2. MODEL TRAINING FUNCTION ---
@st.cache_resource
def train_model(X, y):
    """Trains the Gradient Boosting Regressor model."""
    # Split data into training and test sets
    # The original notebook used random_state=42 and test_size=0.2 [cite: 7]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Initialize and train the Gradient Boosting model 
    gbr = GradientBoostingRegressor(random_state=42)
    gbr.fit(X_train, y_train)
    return gbr

# --- 3. STREAMLIT APPLICATION LAYOUT ---

st.set_page_config(page_title="Life Expectancy Predictor", layout="wide")

st.title("🌍 Life Expectancy Predictor")
st.markdown("Use the model trained on the provided dataset to predict life expectancy based on various health and economic factors.")

# Define the path to the uploaded data file
DATA_FILE = 'Life Expectancy Data.csv'

# Load data, preprocess, and train model
X_processed, y_target, le_country, le_status, scaler, feature_names = load_and_preprocess_data(DATA_FILE)
gbr_model = train_model(X_processed, y_target)

# --- 4. USER INPUTS (Using Streamlit Columns for Better Layout) ---
st.header("Input Features")
col1, col2, col3 = st.columns(3)

# Dictionary to hold the user inputs
user_input = {}

# Column 1 Inputs
with col1:
    user_input['Country'] = st.selectbox("Country", le_country.classes_)
    user_input['Status'] = st.selectbox("Status", le_status.classes_)
    user_input['Year'] = st.slider("Year", 2000, 2015, 2015)
    user_input['Adult Mortality'] = st.number_input("Adult Mortality (per 1000 population)", 0.0, 1000.0, 200.0)
    user_input['infant deaths'] = st.number_input("Infant Deaths (per 1000 population)", 0)
    user_input['Alcohol'] = st.number_input("Alcohol Consumption (litres per capita)", 0.0, 20.0, 5.0)
    user_input['percentage expenditure'] = st.number_input("Percentage Expenditure on Health", 0.0, 10000.0, 500.0)

# Column 2 Inputs
with col2:
    user_input['Hepatitis B'] = st.slider("Hepatitis B Immunization Coverage (%)", 0.0, 100.0, 80.0)
    user_input['Measles'] = st.number_input("Measles Cases (reported)", 0)
    user_input['BMI'] = st.number_input("BMI (Population Average)", 0.0, 80.0, 30.0)
    user_input['under-five deaths'] = st.number_input("Under-five Deaths (per 1000 population)", 0)
    user_input['Polio'] = st.slider("Polio Immunization Coverage (%)", 0.0, 100.0, 80.0)
    user_input['Total expenditure'] = st.number_input("Total Expenditure on Health (% of GDP)", 0.0, 20.0, 6.0)

# Column 3 Inputs
with col3:
    user_input['Diphtheria'] = st.slider("Diphtheria Immunization Coverage (%)", 0.0, 100.0, 80.0)
    user_input['HIV/AIDS'] = st.number_input("HIV/AIDS (deaths per 1000 live births)", 0.0, 50.0, 1.0)
    user_input['GDP'] = st.number_input("GDP (per capita in USD)", 0.0, 100000.0, 10000.0)
    user_input['Population'] = st.number_input("Population", 1000, 1000000000, 1000000)
    user_input['thinness 1-19 years'] = st.number_input("Thinness 1-19 years (%)", 0.0, 50.0, 5.0)
    user_input['thinness 5-9 years'] = st.number_input("Thinness 5-9 years (%)", 0.0, 50.0, 5.0)
    user_input['Income composition of resources'] = st.number_input("Income Composition of Resources (HDI component)", 0.0, 1.0, 0.7)
    user_input['Schooling'] = st.number_input("Schooling (years)", 0.0, 20.0, 12.0)

# --- 5. PREDICTION LOGIC ---

if st.button("Predict Life Expectancy"):
    # Convert user input to a DataFrame
    input_df = pd.DataFrame([user_input])
    
    # 1. Data Cleaning
    input_df.columns = input_df.columns.str.strip()
    
    # 2. Encoding categorical features
    try:
        input_df['Country_Encoded'] = le_country.transform(input_df['Country'])
    except ValueError:
        st.error(f"Country '{input_df['Country'].iloc[0]}' was not in the training data and cannot be encoded.")
        st.stop()

    try:
        input_df['Status_Encoded'] = le_status.transform(input_df['Status'])
    except ValueError:
        st.error(f"Status '{input_df['Status'].iloc[0]}' was not in the training data and cannot be encoded.")
        st.stop()
    
    # Drop original categorical columns
    input_df = input_df.drop(['Country', 'Status'], axis=1)

    # Reorder columns to match training features (crucial for prediction)
    input_df = input_df[feature_names]

    # 3. Scaling numerical features
    input_scaled = scaler.transform(input_df)

    # 4. Make prediction
    prediction = gbr_model.predict(input_scaled)
    
    st.subheader("🎉 Predicted Life Expectancy")
    st.success(f"The predicted life expectancy is **{prediction[0]:.2f} years**.")
    st.info("The model was a Gradient Boosting Regressor which achieved an R² score of **0.847** on the test data[cite: 9].")