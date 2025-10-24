import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="DietSwap Pro",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Custom CSS
# ---------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 20px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    .stButton>button {
        width: 100%;
        background-color: #00C9FF;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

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

    # Add food type classification
    df['type'] = df['name'].apply(
        lambda x: 'Non-Veg' if any(k in x.lower() for k in ['chicken','beef','pork','fish','egg','meat','prawn','shrimp','mutton'])
        else 'Veg'
    )
    
    # Add food category
    df['category'] = df['name'].apply(classify_food_category)
    
    return df

def classify_food_category(food_name):
    """Classify food into categories for better recommendations"""
    food_lower = food_name.lower()
    
    if any(word in food_lower for word in ['breakfast', 'cereal', 'oats', 'pancake', 'waffle']):
        return 'Breakfast'
    elif any(word in food_lower for word in ['salad', 'soup', 'appetizer']):
        return 'Starter'
    elif any(word in food_lower for word in ['burger', 'pizza', 'sandwich', 'wrap', 'rice', 'pasta', 'curry']):
        return 'Main Course'
    elif any(word in food_lower for word in ['dessert', 'cake', 'ice cream', 'cookie', 'chocolate']):
        return 'Dessert'
    elif any(word in food_lower for word in ['juice', 'smoothie', 'coffee', 'tea', 'shake']):
        return 'Beverage'
    elif any(word in food_lower for word in ['snack', 'chips', 'popcorn', 'nuts']):
        return 'Snack'
    else:
        return 'Other'

# ---------------------------
# Health Metrics and Calculations
# ---------------------------
def calculate_bmi(weight, height):
    """Calculate BMI and category"""
    bmi = weight / (height**2)
    if bmi < 18.5:
        category = "Underweight"
        advice = "Focus on calorie-dense, nutrient-rich foods"
    elif 18.5 <= bmi < 24.9:
        category = "Normal"
        advice = "Maintain balanced diet with regular exercise"
    elif 25 <= bmi < 29.9:
        category = "Overweight"
        advice = "Reduce calories and increase physical activity"
    else:
        category = "Obese"
        advice = "Consult healthcare provider, focus on portion control"
    return bmi, category, advice

def calculate_bmr(weight, height, age, gender):
    """Calculate Basal Metabolic Rate using Mifflin-St Jeor Equation"""
    height_cm = height * 100
    if gender == "Male":
        bmr = 10 * weight + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height_cm - 5 * age - 161
    return bmr

def calculate_tdee(bmr, activity_level):
    """Calculate Total Daily Energy Expenditure"""
    activity_multipliers = {
        "Sedentary (little or no exercise)": 1.2,
        "Lightly active (exercise 1-3 days/week)": 1.375,
        "Moderately active (exercise 3-5 days/week)": 1.55,
        "Very active (exercise 6-7 days/week)": 1.725,
        "Extremely active (physical job or training twice/day)": 1.9
    }
    return bmr * activity_multipliers[activity_level]

def calculate_target_calories(tdee, goal):
    """Calculate target daily calories based on goal"""
    if goal == "Weight Loss":
        return tdee - 500  # 500 calorie deficit for ~0.5kg/week loss
    elif goal == "Muscle Gain":
        return tdee + 300  # 300 calorie surplus
    elif goal == "Maintenance":
        return tdee
    elif goal == "Aggressive Weight Loss":
        return tdee - 750  # 750 calorie deficit
    else:
        return tdee

def calculate_macros(target_calories, goal, diet_type):
    """Calculate macro distribution based on goal"""
    if goal in ["Muscle Gain", "Athletic Performance"]:
        protein_ratio = 0.30
        carb_ratio = 0.45
        fat_ratio = 0.25
    elif goal in ["Weight Loss", "Aggressive Weight Loss"]:
        protein_ratio = 0.35
        carb_ratio = 0.35
        fat_ratio = 0.30
    elif goal == "Heart Health":
        protein_ratio = 0.25
        carb_ratio = 0.45
        fat_ratio = 0.30
    elif goal == "Diabetes Management":
        protein_ratio = 0.30
        carb_ratio = 0.40
        fat_ratio = 0.30
    else:
        protein_ratio = 0.25
        carb_ratio = 0.50
        fat_ratio = 0.25
    
    protein_g = (target_calories * protein_ratio) / 4
    carbs_g = (target_calories * carb_ratio) / 4
    fat_g = (target_calories * fat_ratio) / 9
    
    return {
        'protein': protein_g,
        'carbs': carbs_g,
        'fat': fat_g
    }

# ---------------------------
# Advanced Scoring System
# ---------------------------
def calculate_advanced_health_score(row, goal, health_conditions):
    """Calculate health score based on user goals and conditions"""
    score = 0
    
    # Base nutritional quality
    score += row['protein'] * 2.5  # Protein is valuable
    score += row['fiber'] * 2.0    # Fiber is important
    score -= row['calories'] * 0.5  # Lower calories generally better
    score -= row['fat'] * 0.8       # Lower fat
    score -= row['sodium'] * 1.5    # Lower sodium
    
    # Goal-specific adjustments
    if goal in ["Weight Loss", "Aggressive Weight Loss"]:
        score += row['fiber'] * 1.5
        score -= row['calories'] * 1.0
        score -= row['fat'] * 0.5
    elif goal == "Muscle Gain":
        score += row['protein'] * 2.0
        score += row['carbohydrate'] * 0.5
    elif goal == "Heart Health":
        score -= row['sodium'] * 2.0
        score -= row['fat'] * 1.0
        score += row['fiber'] * 1.5
    elif goal == "Diabetes Management":
        score -= row['carbohydrate'] * 1.0
        score += row['fiber'] * 2.0
        score += row['protein'] * 1.0
    
    # Health condition adjustments
    if "High Blood Pressure" in health_conditions:
        score -= row['sodium'] * 2.0
    if "High Cholesterol" in health_conditions:
        score -= row['fat'] * 1.5
    if "Diabetes" in health_conditions:
        score -= row['carbohydrate'] * 1.0
    
    return score

# ---------------------------
# Recommendation System
# ---------------------------
class AdvancedRecommendationSystem:
    def __init__(self, df, goal, health_conditions, diet_type):
        self.df = df.copy()
        self.goal = goal
        self.health_conditions = health_conditions
        self.diet_type = diet_type
        
        # Calculate health scores
        self.df['health_score'] = self.df.apply(
            lambda row: calculate_advanced_health_score(row, goal, health_conditions),
            axis=1
        )
        
        # Prepare for KNN
        self.scaler = StandardScaler()
        self.nutrients = ['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']
        
        # Create weighted features based on goal
        self.prepare_weighted_features()
        
        # Fit KNN model
        self.knn = NearestNeighbors(n_neighbors=20, metric='euclidean')
        self.knn.fit(self.X)
    
    def prepare_weighted_features(self):
        """Create weighted feature matrix based on user goals"""
        weights = self.get_nutrient_weights()
        
        X = self.df[self.nutrients].copy()
        for nutrient, weight in weights.items():
            if nutrient in X.columns:
                X[nutrient] = X[nutrient] * weight
        
        self.X = self.scaler.fit_transform(X)
    
    def get_nutrient_weights(self):
        """Get nutrient importance weights based on goal"""
        if self.goal in ["Weight Loss", "Aggressive Weight Loss"]:
            return {'calories': 2.0, 'protein': 1.5, 'fiber': 1.8, 'fat': 1.3, 'sodium': 1.2, 'carbohydrate': 1.0}
        elif self.goal == "Muscle Gain":
            return {'protein': 2.5, 'carbohydrate': 1.5, 'calories': 1.3, 'fat': 1.0, 'fiber': 1.0, 'sodium': 1.0}
        elif self.goal == "Heart Health":
            return {'sodium': 2.5, 'fat': 2.0, 'fiber': 1.8, 'protein': 1.2, 'calories': 1.0, 'carbohydrate': 1.0}
        elif self.goal == "Diabetes Management":
            return {'carbohydrate': 2.0, 'fiber': 2.0, 'protein': 1.5, 'fat': 1.2, 'sodium': 1.0, 'calories': 1.0}
        else:
            return {'calories': 1.0, 'protein': 1.0, 'fat': 1.0, 'carbohydrate': 1.0, 'fiber': 1.0, 'sodium': 1.0}
    
    def recommend(self, food_name, allergies=None, num_results=10):
        """Get recommendations for a food item"""
        # Find the food
        food_matches = self.df[self.df['name'].str.lower() == food_name.lower()]
        if food_matches.empty:
            return None, None
        
        idx = food_matches.index[0]
        original = self.df.iloc[idx]
        
        # Get similar foods
        distances, indices = self.knn.kneighbors([self.X[idx]])
        
        # Get substitutes
        substitutes = self.df.iloc[indices[0][1:]].copy()
        
        # Filter by diet type
        if self.diet_type == "Vegetarian":
            substitutes = substitutes[substitutes['type'] == 'Veg']
        elif self.diet_type == "Non-Vegetarian":
            substitutes = substitutes[substitutes['type'] == 'Non-Veg']
        
        # Filter by allergies
        if allergies:
            for allergy in allergies:
                substitutes = substitutes[~substitutes['name'].str.contains(allergy, case=False, na=False)]
        
        # Filter healthier options (better health score)
        substitutes = substitutes[substitutes['health_score'] > original['health_score']]
        
        # Sort by health score
        substitutes = substitutes.sort_values(by='health_score', ascending=False).head(num_results)
        
        return original, substitutes

# ---------------------------
# Visualization Functions
# ---------------------------
def plot_nutrition_comparison(original, substitute):
    """Create radar chart comparing nutritional profiles"""
    categories = ['Calories', 'Protein', 'Fat', 'Carbs', 'Fiber', 'Sodium']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=[original['calories'], original['protein'], original['fat'], 
           original['carbohydrate'], original['fiber'], original['sodium']],
        theta=categories,
        fill='toself',
        name='Original',
        line_color='red'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=[substitute['calories'], substitute['protein'], substitute['fat'],
           substitute['carbohydrate'], substitute['fiber'], substitute['sodium']],
        theta=categories,
        fill='toself',
        name='Substitute',
        line_color='green'
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(original[['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']].max(),
                                                              substitute[['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']].max())])),
        showlegend=True,
        title="Nutritional Profile Comparison"
    )
    
    return fig

def plot_macro_distribution(target_macros):
    """Plot target macro distribution"""
    labels = ['Protein', 'Carbs', 'Fat']
    values = [target_macros['protein'], target_macros['carbs'], target_macros['fat']]
    
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
    fig.update_layout(title="Target Daily Macro Distribution (grams)")
    
    return fig

# ---------------------------
# Load Data
# ---------------------------
df = load_data()

# ---------------------------
# Streamlit App
# ---------------------------
st.markdown('<p class="main-header">🥗 DIETSWAP PRO: Advanced AI-Powered Nutrition Optimizer</p>', unsafe_allow_html=True)

# Create tabs for different functionalities
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Personalized Recommendations", 
    "🔍 Food Database Explorer",
    "📊 Nutrition Analytics",
    "📋 Meal Planning"
])

# ---------------------------
# TAB 1: Personalized Recommendations
# ---------------------------
with tab1:
    st.header("Personalized Health & Nutrition Goals")
    
    # Sidebar - User Profile
    with st.sidebar:
        st.header("👤 User Profile")
        
        # Basic Info
        st.subheader("Basic Information")
        age = st.number_input("Age (years):", min_value=10, max_value=100, value=30)
        gender = st.selectbox("Gender:", ["Male", "Female"])
        weight = st.number_input("Weight (kg):", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
        height = st.number_input("Height (m):", min_value=1.0, max_value=2.5, value=1.70, step=0.01)
        
        # Activity Level
        st.subheader("Activity Level")
        activity_level = st.selectbox(
            "Physical Activity:",
            ["Sedentary (little or no exercise)",
             "Lightly active (exercise 1-3 days/week)",
             "Moderately active (exercise 3-5 days/week)",
             "Very active (exercise 6-7 days/week)",
             "Extremely active (physical job or training twice/day)"]
        )
        
        # Health Goals
        st.subheader("Health Goals")
        goal = st.selectbox(
            "Primary Goal:",
            ["Weight Loss", "Muscle Gain", "Maintenance", 
             "Heart Health", "Diabetes Management", 
             "Aggressive Weight Loss", "Athletic Performance"]
        )
        
        # Diet Preference
        st.subheader("Dietary Preferences")
        diet_type = st.selectbox(
            "Diet Type:",
            ["Both (Veg & Non-Veg)", "Vegetarian", "Non-Vegetarian"]
        )
        
        # Health Conditions
        st.subheader("Health Conditions")
        health_conditions = st.multiselect(
            "Select applicable conditions:",
            ["None", "High Blood Pressure", "High Cholesterol", 
             "Diabetes", "Heart Disease", "Kidney Disease"]
        )
        
        # Allergies
        allergies_input = st.text_input("Food Allergies (comma separated):")
        allergy_list = [a.strip() for a in allergies_input.split(',')] if allergies_input else []
    
    # Calculate health metrics
    bmi, bmi_category, bmi_advice = calculate_bmi(weight, height)
    bmr = calculate_bmr(weight, height, age, gender)
    tdee = calculate_tdee(bmr, activity_level)
    target_calories = calculate_target_calories(tdee, goal)
    target_macros = calculate_macros(target_calories, goal, diet_type)
    
    # Display health metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("BMI", f"{bmi:.1f}", bmi_category)
    with col2:
        st.metric("BMR", f"{bmr:.0f} kcal")
    with col3:
        st.metric("TDEE", f"{tdee:.0f} kcal")
    with col4:
        st.metric("Target Calories", f"{target_calories:.0f} kcal")
    
    # Display advice and macros
    st.info(f"💡 **Health Advice:** {bmi_advice}")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(plot_macro_distribution(target_macros), use_container_width=True)
    with col2:
        st.subheader("Target Daily Macros")
        st.write(f"🥩 **Protein:** {target_macros['protein']:.1f}g")
        st.write(f"🍚 **Carbohydrates:** {target_macros['carbs']:.1f}g")
        st.write(f"🥑 **Fats:** {target_macros['fat']:.1f}g")
    
    st.divider()
    
    # Food Selection
    st.subheader("🍽️ Select Foods for Healthier Alternatives")
    
    # Filter foods based on diet preference
    if diet_type == "Vegetarian":
        available_foods = sorted(df[df['type'] == 'Veg']['name'].unique())
    elif diet_type == "Non-Vegetarian":
        available_foods = sorted(df[df['type'] == 'Non-Veg']['name'].unique())
    else:
        available_foods = sorted(df['name'].unique())
    
    selected_foods = st.multiselect(
        "Select foods you want to find healthier alternatives for:",
        available_foods,
        help="You can select multiple foods"
    )
    
    num_recommendations = st.slider("Number of recommendations per food:", 5, 20, 10)
    
    if st.button("🚀 Generate Personalized Recommendations", type="primary"):
        if not selected_foods:
            st.error("⚠️ Please select at least one food item.")
        else:
            # Initialize recommendation system
            rec_system = AdvancedRecommendationSystem(
                df, goal, health_conditions, diet_type
            )
            
            # Generate recommendations for each selected food
            for food in selected_foods:
                st.markdown(f"### 🔍 Analyzing: **{food}**")
                
                original, substitutes = rec_system.recommend(
                    food, allergy_list, num_recommendations
                )
                
                if original is None:
                    st.error(f"❌ Food '{food}' not found in database.")
                    continue
                
                if substitutes is None or len(substitutes) == 0:
                    st.warning(f"⚠️ No healthier alternatives found for '{food}' matching your criteria.")
                    continue
                
                # Display original food info
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.markdown("#### 📍 Original Food")
                    st.dataframe(
                        original[['name', 'calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium', 'type']].to_frame().T,
                        hide_index=True
                    )
                
                with col2:
                    if len(substitutes) > 0:
                        # Comparison chart with top substitute
                        top_substitute = substitutes.iloc[0]
                        st.plotly_chart(
                            plot_nutrition_comparison(original, top_substitute),
                            use_container_width=True
                        )
                
                # Display recommendations
                st.markdown("#### ✅ Healthier Alternatives")
                
                # Prepare display dataframe
                display_cols = ['name', 'calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium', 'type', 'health_score']
                substitutes_display = substitutes[display_cols].copy()
                substitutes_display.columns = ['Food Name', 'Calories', 'Protein (g)', 'Fat (g)', 'Carbs (g)', 'Fiber (g)', 'Sodium (mg)', 'Type', 'Health Score']
                
                # Calculate improvements
                substitutes_display['Calorie Reduction'] = original['calories'] - substitutes['calories'].values
                substitutes_display['Protein Boost'] = substitutes['protein'].values - original['protein']
                
                # Format numeric columns
                for col in ['Calories', 'Protein (g)', 'Fat (g)', 'Carbs (g)', 'Fiber (g)', 'Sodium (mg)', 'Health Score', 'Calorie Reduction', 'Protein Boost']:
                    substitutes_display[col] = substitutes_display[col].round(2)
                
                st.dataframe(
                    substitutes_display,
                    hide_index=True,
                    use_container_width=True
                )
                
                # Show improvement summary
                avg_cal_reduction = (original['calories'] - substitutes['calories'].mean())
                avg_protein_increase = (substitutes['protein'].mean() - original['protein'])
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Avg. Calorie Reduction",
                        f"{avg_cal_reduction:.1f} kcal",
                        delta=f"{(avg_cal_reduction/original['calories']*100):.1f}%"
                    )
                with col2:
                    st.metric(
                        "Avg. Protein Increase",
                        f"{avg_protein_increase:.1f}g",
                        delta=f"{(avg_protein_increase/original['protein']*100 if original['protein'] > 0 else 0):.1f}%"
                    )
                with col3:
                    st.metric(
                        "Health Score Improvement",
                        f"{(substitutes['health_score'].mean() - original['health_score']):.2f}",
                        delta="Better"
                    )
                
                st.divider()

# ---------------------------
# TAB 2: Food Database Explorer
# ---------------------------
with tab2:
    st.header("🔍 Food Database Explorer")
    st.write("Search and explore our comprehensive food database with advanced filtering")
    
    # Search and filter
    col1, col2, col3 = st.columns(3)
    
    with col1:
        search_term = st.text_input("🔎 Search food by name:", "")
    with col2:
        category_filter = st.multiselect(
            "Category:",
            ['All'] + sorted(df['category'].unique().tolist())
        )
    with col3:
        type_filter = st.multiselect(
            "Type:",
            ['All', 'Veg', 'Non-Veg']
        )
    
    # Nutrient range filters
    st.subheader("📊 Nutrient Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        cal_range = st.slider(
            "Calories",
            float(df['calories'].min()),
            float(df['calories'].max()),
            (float(df['calories'].min()), float(df['calories'].max()))
        )
    with col2:
        protein_range = st.slider(
            "Protein (g)",
            float(df['protein'].min()),
            float(df['protein'].max()),
            (float(df['protein'].min()), float(df['protein'].max()))
        )
    with col3:
        sodium_range = st.slider(
            "Sodium (mg)",
            float(df['sodium'].min()),
            float(df['sodium'].max()),
            (float(df['sodium'].min()), float(df['sodium'].max()))
        )
    
    # Apply filters
    filtered_df = df.copy()
    
    if search_term:
        filtered_df = filtered_df[filtered_df['name'].str.contains(search_term, case=False, na=False)]
    
    if category_filter and 'All' not in category_filter:
        filtered_df = filtered_df[filtered_df['category'].isin(category_filter)]
    
    if type_filter and 'All' not in type_filter:
        filtered_df = filtered_df[filtered_df['type'].isin(type_filter)]
    
    filtered_df = filtered_df[
        (filtered_df['calories'] >= cal_range[0]) & (filtered_df['calories'] <= cal_range[1]) &
        (filtered_df['protein'] >= protein_range[0]) & (filtered_df['protein'] <= protein_range[1]) &
        (filtered_df['sodium'] >= sodium_range[0]) & (filtered_df['sodium'] <= sodium_range[1])
    ]
    
    st.write(f"**Found {len(filtered_df)} foods matching your criteria**")
    
    # Display results
    if len(filtered_df) > 0:
        display_df = filtered_df[['name', 'category', 'type', 'calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']].copy()
        display_df.columns = ['Food Name', 'Category', 'Type', 'Calories', 'Protein (g)', 'Fat (g)', 'Carbs (g)', 'Fiber (g)', 'Sodium (mg)']
        
        st.dataframe(
            display_df.round(2),
            hide_index=True,
            use_container_width=True,
            height=400
        )
        
        # Visualizations
        st.subheader("📈 Nutrient Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(
                filtered_df,
                x='calories',
                y='protein',
                color='type',
                hover_data=['name'],
                title="Calories vs Protein",
                labels={'calories': 'Calories', 'protein': 'Protein (g)'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(
                filtered_df,
                x='category',
                y='calories',
                color='type',
                title="Calories by Category",
                labels={'calories': 'Calories', 'category': 'Category'}
            )
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# TAB 3: Nutrition Analytics
# ---------------------------
with tab3:
    st.header("📊 Nutrition Analytics & Insights")
    
    # Overall database statistics
    st.subheader("Database Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Foods", len(df))
    with col2:
        st.metric("Vegetarian", len(df[df['type'] == 'Veg']))
    with col3:
        st.metric("Non-Vegetarian", len(df[df['type'] == 'Non-Veg']))
    with col4:
        st.metric("Categories", df['category'].nunique())
    
    # Nutrient statistics
    st.subheader("Average Nutrient Content by Category")
    
    category_stats = df.groupby('category')[['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']].mean().round(2)
    
    fig = px.bar(
        category_stats.reset_index(),
        x='category',
        y=['calories', 'protein', 'fat', 'carbohydrate'],
        title="Average Macronutrients by Food Category",
        barmode='group',
        labels={'value': 'Amount', 'category': 'Category', 'variable': 'Nutrient'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Top/Bottom foods by different metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Top 10 Highest Protein Foods")
        top_protein = df.nlargest(10, 'protein')[['name', 'protein', 'calories', 'type']]
        top_protein.columns = ['Food', 'Protein (g)', 'Calories', 'Type']
        st.dataframe(top_protein.round(2), hide_index=True, use_container_width=True)
    
    with col2:
        st.subheader("🥇 Top 10 Highest Fiber Foods")
        top_fiber = df.nlargest(10, 'fiber')[['name', 'fiber', 'calories', 'type']]
        top_fiber.columns = ['Food', 'Fiber (g)', 'Calories', 'Type']
        st.dataframe(top_fiber.round(2), hide_index=True, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚠️ Top 10 Highest Sodium Foods")
        top_sodium = df.nlargest(10, 'sodium')[['name', 'sodium', 'calories', 'type']]
        top_sodium.columns = ['Food', 'Sodium (mg)', 'Calories', 'Type']
        st.dataframe(top_sodium.round(2), hide_index=True, use_container_width=True)
    
    with col2:
        st.subheader("🔥 Top 10 Highest Calorie Foods")
        top_calories = df.nlargest(10, 'calories')[['name', 'calories', 'protein', 'type']]
        top_calories.columns = ['Food', 'Calories', 'Protein (g)', 'Type']
        st.dataframe(top_calories.round(2), hide_index=True, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("🔗 Nutrient Correlations")
    corr_data = df[['calories', 'protein', 'fat', 'carbohydrate', 'fiber', 'sodium']].corr()
    
    fig = px.imshow(
        corr_data,
        text_auto='.2f',
        aspect="auto",
        title="Correlation Between Nutrients",
        color_continuous_scale='RdBu_r'
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# TAB 4: Meal Planning
# ---------------------------
with tab4:
    st.header("📋 AI-Powered Meal Planner")
    st.write("Create balanced meal plans based on your daily calorie and macro targets")
    
    # Use calculated values from sidebar
    if 'target_calories' in locals():
        daily_target = target_calories
        daily_macros = target_macros
    else:
        daily_target = 2000
        daily_macros = {'protein': 150, 'carbs': 250, 'fat': 67}
    
    st.info(f"🎯 Daily Target: {daily_target:.0f} calories | Protein: {daily_macros['protein']:.0f}g | Carbs: {daily_macros['carbs']:.0f}g | Fat: {daily_macros['fat']:.0f}g")
    
    # Meal planning options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        num_meals = st.selectbox("Number of meals per day:", [3, 4, 5, 6], index=0)
    with col2:
        planning_days = st.selectbox("Plan for how many days:", [1, 3, 5, 7], index=0)
    with col3:
        meal_variety = st.slider("Variety (unique foods):", 1, 10, 5)
    
    # Meal distribution
    st.subheader("Meal Calorie Distribution")
    
    if num_meals == 3:
        default_dist = [30, 40, 30]
        meal_names = ["Breakfast", "Lunch", "Dinner"]
    elif num_meals == 4:
        default_dist = [25, 30, 25, 20]
        meal_names = ["Breakfast", "Mid-Morning Snack", "Lunch", "Dinner"]
    elif num_meals == 5:
        default_dist = [20, 15, 30, 15, 20]
        meal_names = ["Breakfast", "Mid-Morning Snack", "Lunch", "Evening Snack", "Dinner"]
    else:
        default_dist = [20, 10, 25, 10, 25, 10]
        meal_names = ["Breakfast", "Snack 1", "Lunch", "Snack 2", "Dinner", "Snack 3"]
    
    meal_percentages = []
    cols = st.columns(num_meals)
    for i, col in enumerate(cols):
        with col:
            pct = st.number_input(
                f"{meal_names[i]} %",
                min_value=10,
                max_value=50,
                value=default_dist[i],
                step=5
            )
            meal_percentages.append(pct)
    
    total_pct = sum(meal_percentages)
    if total_pct != 100:
        st.warning(f"⚠️ Meal percentages sum to {total_pct}%. Please adjust to total 100%")
    
    if st.button("🍽️ Generate Meal Plan", type="primary"):
        if total_pct != 100:
            st.error("Please ensure meal percentages total 100%")
        else:
            st.success(f"✅ Generating {planning_days}-day meal plan with {num_meals} meals per day...")
            
            for day in range(1, planning_days + 1):
                st.markdown(f"### 📅 Day {day}")
                
                daily_foods = []
                daily_calories = 0
                daily_protein = 0
                daily_carbs = 0
                daily_fat = 0
                
                for meal_idx, meal_name in enumerate(meal_names):
                    meal_target_cal = (meal_percentages[meal_idx] / 100) * daily_target
                    
                    st.markdown(f"#### {meal_name} (Target: {meal_target_cal:.0f} kcal)")
                    
                    # Filter appropriate foods for meal type
                    if 'breakfast' in meal_name.lower():
                        meal_foods = df[df['category'].isin(['Breakfast', 'Beverage', 'Other'])]
                    elif 'snack' in meal_name.lower():
                        meal_foods = df[df['category'].isin(['Snack', 'Starter', 'Beverage'])]
                    elif 'lunch' in meal_name.lower() or 'dinner' in meal_name.lower():
                        meal_foods = df[df['category'].isin(['Main Course', 'Starter', 'Other'])]
                    else:
                        meal_foods = df.copy()
                    
                    # Apply diet preference
                    if 'diet_type' in locals():
                        if diet_type == "Vegetarian":
                            meal_foods = meal_foods[meal_foods['type'] == 'Veg']
                        elif diet_type == "Non-Vegetarian":
                            meal_foods = meal_foods[meal_foods['type'] == 'Non-Veg']
                    
                    # Find foods close to target calories
                    meal_foods['cal_diff'] = abs(meal_foods['calories'] - meal_target_cal)
                    meal_foods = meal_foods.nsmallest(meal_variety * 2, 'cal_diff')
                    
                    # Calculate health scores
                    if 'goal' in locals() and 'health_conditions' in locals():
                        meal_foods['meal_score'] = meal_foods.apply(
                            lambda row: calculate_advanced_health_score(row, goal, health_conditions),
                            axis=1
                        )
                    else:
                        meal_foods['meal_score'] = (meal_foods['protein'] + meal_foods['fiber']) / (meal_foods['calories'] + 1)
                    
                    # Select best option
                    best_foods = meal_foods.nlargest(meal_variety, 'meal_score')
                    
                    if len(best_foods) > 0:
                        selected_food = best_foods.sample(1).iloc[0]
                        
                        daily_foods.append(selected_food['name'])
                        daily_calories += selected_food['calories']
                        daily_protein += selected_food['protein']
                        daily_carbs += selected_food['carbohydrate']
                        daily_fat += selected_food['fat']
                        
                        # Display meal
                        meal_col1, meal_col2 = st.columns([2, 1])
                        with meal_col1:
                            st.write(f"**{selected_food['name']}** ({selected_food['type']})")
                            st.write(f"Calories: {selected_food['calories']:.0f} | Protein: {selected_food['protein']:.1f}g | Carbs: {selected_food['carbohydrate']:.1f}g | Fat: {selected_food['fat']:.1f}g")
                        with meal_col2:
                            if abs(selected_food['calories'] - meal_target_cal) <= meal_target_cal * 0.2:
                                st.success("✅ Good match")
                            else:
                                st.info("ℹ️ Close match")
                
                # Daily summary
                st.markdown("---")
                st.subheader(f"Day {day} Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    cal_diff = daily_calories - daily_target
                    st.metric("Total Calories", f"{daily_calories:.0f}", f"{cal_diff:+.0f}")
                with col2:
                    prot_diff = daily_protein - daily_macros['protein']
                    st.metric("Total Protein", f"{daily_protein:.1f}g", f"{prot_diff:+.1f}g")
                with col3:
                    carb_diff = daily_carbs - daily_macros['carbs']
                    st.metric("Total Carbs", f"{daily_carbs:.1f}g", f"{carb_diff:+.1f}g")
                with col4:
                    fat_diff = daily_fat - daily_macros['fat']
                    st.metric("Total Fat", f"{daily_fat:.1f}g", f"{fat_diff:+.1f}g")
                
                # Show if within targets
                cal_variance = abs(daily_calories - daily_target) / daily_target * 100
                if cal_variance <= 10:
                    st.success(f"🎯 Excellent! Within {cal_variance:.1f}% of daily target")
                elif cal_variance <= 20:
                    st.info(f"ℹ️ Good! Within {cal_variance:.1f}% of daily target")
                else:
                    st.warning(f"⚠️ {cal_variance:.1f}% variance from target. Consider adjusting portions.")
                
                st.markdown("---")

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>DietSwap Pro</strong> - AI-Powered Nutrition Intelligence Platform</p>
    <p>🎯 Personalized | 🔬 Science-Based | 💪 Results-Driven</p>
    <p style='font-size: 12px;'>Disclaimer: This tool provides general nutritional guidance. 
    Always consult healthcare professionals for medical advice.</p>
</div>
""", unsafe_allow_html=True)