import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

# ---------------------------
# Load Dataset
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_excel("nutrition.xlsx")
    df = df.dropna(subset=['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium'])
    df = df.drop_duplicates()

    # Remove units from numeric columns and convert to float
    for col in ['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']:
        df[col] = df[col].astype(str).str.extract(r'([\d\.]+)').astype(float)

    df['type'] = df['name'].apply(
        lambda x: 'Non-Veg' if any(k in x.lower() for k in ['chicken','beef','pork','fish','egg','meat'])
        else 'Veg'
    )
    return df

df = load_data()

# ---------------------------
# Normalize and prepare
# ---------------------------
scaler = MinMaxScaler()
nutrients = ['calories','protein','fat','carbohydrate','fiber','sodium']
df[nutrients] = scaler.fit_transform(df[nutrients])
df['health_score'] = (df['protein'] + df['fiber']) / (df['calories'] + df['fat'] + df['sodium'] + 1e-6)

X = df[nutrients].values
knn = NearestNeighbors(n_neighbors=10, metric='euclidean')
knn.fit(X)

# ---------------------------
# Helper functions
# ---------------------------
def calculate_bmi(weight, height):
    bmi = weight / (height**2)
    if bmi < 18.5:
        category = "Underweight"
    elif 18.5 <= bmi < 24.9:
        category = "Normal"
    elif 25 <= bmi < 29.9:
        category = "Overweight"
    else:
        category = "Obese"
    return bmi, category

def recommend_healthier_food(food_name, diet_type, allergies):
    if food_name.lower() not in df['name'].str.lower().values:
        st.error(f"Food '{food_name}' not found in database.")
        return None, None

    idx = df[df['name'].str.lower() == food_name.lower()].index[0]
    distances, indices = knn.kneighbors([X[idx]])

    original = df.iloc[idx]
    substitutes = df.iloc[indices[0][1:]].copy()

    if allergies:
        for allergy in allergies:
            substitutes = substitutes[~substitutes['name'].str.contains(allergy, case=False)]

    substitutes = substitutes.sort_values(by='health_score', ascending=False)
    return original, substitutes

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🥗 DIETSWAP: ML-Based Healthy Food Substitution System")

st.sidebar.header("User Details")
weight = st.sidebar.number_input("Weight (kg):", min_value=30.0, max_value=150.0, step=1.0)
height = st.sidebar.number_input("Height (m):", min_value=1.0, max_value=2.5, step=0.01)
veg_foods = sorted(df[df['type'] == 'Veg']['name'].unique())
non_veg_foods = sorted(df[df['type'] == 'Non-Veg']['name'].unique())

st.subheader("Select Food(s)")
col1, col2 = st.columns(2)
with col1:
    selected_veg = st.multiselect("Veg Foods:", veg_foods, key="veg")
with col2:
    selected_non_veg = st.multiselect("Non-Veg Foods:", non_veg_foods, key="nonveg")

selected_foods = selected_veg + selected_non_veg

allergies = st.text_input("Enter Allergies (comma separated):")

col1, col2 = st.columns(2)
with col1:
    num_veg_subs = st.number_input("Number of Veg Substitutes:", min_value=0, max_value=10, value=5)
with col2:
    num_non_veg_subs = st.number_input("Number of Non-Veg Substitutes:", min_value=0, max_value=10, value=5)

if st.button("Find Healthier Alternatives"):
    if not selected_foods:
        st.error("Please select at least one food.")
    else:
        bmi, category = calculate_bmi(weight, height)
        st.write(f"### 🧍 Your BMI: {bmi:.2f} ({category})")

        allergy_list = [a.strip() for a in allergies.split(',')] if allergies else []

        for food in selected_foods:
            original, substitutes = recommend_healthier_food(food, None, allergy_list)

            if original is not None:
                st.subheader(f"🍔 Original Food: {food}")
                st.dataframe(original.to_frame().T)

                veg_subs = substitutes[substitutes['type'] == 'Veg'].head(num_veg_subs)
                non_veg_subs = substitutes[substitutes['type'] == 'Non-Veg'].head(num_non_veg_subs)

                if not veg_subs.empty:
                    st.subheader(f"🥦 Veg Healthier Substitutes for {food}:")
                    st.dataframe(veg_subs[['name','calories','protein','fat','fiber','sodium','health_score']])

                if not non_veg_subs.empty:
                    st.subheader(f"🍖 Non-Veg Healthier Substitutes for {food}:")
                    st.dataframe(non_veg_subs[['name','calories','protein','fat','fiber','sodium','health_score']])
