import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Student Result Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------
# Custom CSS
# ---------------------------------
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: llinear-gradient(90deg, #3F2B96 0%, #A8C0FF 100%);
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main container */
    .main-container {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        margin: 2rem auto;
        max-width: 1200px;
    }
    
    /* Header Styles */
    .header-container {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #1F4E79 0%, #4A90E2 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(31, 78, 121, 0.4);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .subtitle {
        color: rgba(255,255,255,0.95);
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Card Styles */
    .input-card {
        background: #FFFFFF;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(31, 78, 121, 0.15);
        margin-bottom: 1.5rem;
        border: 1px solid #E8F0F8;
    }
    
    .card-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1F4E79;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Input Labels */
    .stSlider label, .stRadio label, .stSelectbox label {
        font-weight: 600;
        color: #2d3748;
        font-size: 1.1rem;
    }
    
    /* Button Styles */
    .stButton > button {
        background: linear-gradient(135deg, #1F4E79 0%, #4A90E2 100%);
        color: white;
        font-size: 1.3rem;
        font-weight: 600;
        padding: 0.8rem 2rem;
        border-radius: 50px;
        border: none;
        box-shadow: 0 10px 30px rgba(31, 78, 121, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 40px rgba(74, 144, 226, 0.5);
        background: linear-gradient(135deg, #4A90E2 0%, #1F4E79 100%);
    }
    
    /* Result Cards */
    .result-card {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 2rem 0;
        animation: slideIn 0.5s ease;
    }
    
    .pass-card {
        background: linear-gradient(135deg, #D4EDDA 0%, #C3E6CB 100%);
        border: 3px solid #2ECC71;
        box-shadow: 0 10px 30px rgba(46, 204, 113, 0.2);
    }
    
    .supp-card {
        background: linear-gradient(135deg, #F8D7DA 0%, #F5C6CB 100%);
        border: 3px solid #E74C3C;
        box-shadow: 0 10px 30px rgba(231, 76, 60, 0.2);
    }
    
    .result-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-text {
        font-size: 1.2rem;
        color: #2d3748;
    }
    
    /* Info Cards */
    .info-card {
        background: #F7FBFF;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #4A90E2;
        margin: 1rem 0;
        box-shadow: 0 3px 10px rgba(31, 78, 121, 0.1);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: white;
        margin-top: 3rem;
    }
    
    /* Animation */
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Metric Cards */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1.5rem 0;
    }
    
    .metric-card {
        flex: 1;
        background: #FFFFFF;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 3px 10px rgba(31, 78, 121, 0.1);
        border: 1px solid #E8F0F8;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1F4E79;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #718096;
        margin-top: 0.5rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------------
# Load Model
# ---------------------------------
@st.cache_resource
def load_model():
    return joblib.load("student_pass_prediction_model_adv.pkl")

model = load_model()

# ---------------------------------
# Header
# ---------------------------------
st.markdown("""
    <div class="header-container">
        <h1 class="main-title">🎓 Student Performance Predictor</h1>
        <p class="subtitle">Advanced AI-powered academic outcome prediction system</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------
# Layout: Two Columns
# ---------------------------------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("""
        <div class="card-title">
            📊 Academic Performance Metrics
        </div>
    """, unsafe_allow_html=True)
    
    # Continuous Assessment
    st.markdown("### 📝 Continuous Assessment")
    ca = st.slider(
        "Score (0–40)",
        0, 40, 20,
        help="Total marks obtained in continuous assessment"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Study Hours
    st.markdown("### ⏰ Study Hours")
    study_hours = st.slider(
        "Hours per Day",
        min_value=0.0,
        max_value=10.0,
        value=4.0,
        step=0.5,
        help="Average daily study hours"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Learning Rate
    st.markdown("### 🧠 Learning Rate")
    learning_rate = st.slider(
        "Comprehension Level (0–1)",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Student's learning and comprehension rate"
    )

with col2:
    st.markdown("""
        <div class="card-title">
            👤 Behavioral & Attendance Factors
        </div>
    """, unsafe_allow_html=True)
    
    # Contradiction
    st.markdown("### 🤝 Teacher Relationship")
    contradiction = st.radio(
        "Contradiction with Teacher",
        options=[0, 1],
        format_func=lambda x: "✅ No Conflict" if x == 0 else "⚠️ Has Conflicts",
        help="Indicates behavioral relationship with teachers"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Attendance
    st.markdown("### 📅 Attendance Record")
    attendance = st.selectbox(
        "Attendance Level",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "🟢 High (90-100%)",
            2: "🟡 Medium (70-89%)",
            3: "🔴 Low (<70%)"
        }[x],
        help="Overall class attendance level"
    )
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Info Box
    st.markdown("""
        <div class="info-card">
            <strong>💡 Quick Tips:</strong><br>
            • All fields are required for accurate prediction<br>
            • Higher scores indicate better performance<br>
            • Results are AI-generated estimations
        </div>
    """, unsafe_allow_html=True)

# ---------------------------------
# Predict Button
# ---------------------------------
st.markdown("<br>", unsafe_allow_html=True)

col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_button = st.button("🔮 Predict Student Outcome", use_container_width=True)

# ---------------------------------
# Prediction Logic
# ---------------------------------
if predict_button:
    with st.spinner('🤖 Analyzing student data...'):
        # Create input dataframe
        new_student = pd.DataFrame({
            "continuous_assessment": [ca],
            "hours_of_study_per_day": [study_hours],
            "learning_rate": [learning_rate],
            "contradiction_with_teacher": [contradiction],
            "attendance_level": [attendance]
        })
        
        # Prediction
        prediction = model.predict(new_student)[0]
        result = "PASS" if prediction == 1 else "SUPPLEMENTARY"
        
        # Display Result
        st.markdown("<br>", unsafe_allow_html=True)
        
        if result == "PASS":
            st.markdown("""
                <div class="result-card pass-card">
                    <div class="result-icon">✅</div>
                    <div class="result-title" style="color: #2ECC71;">PASS PREDICTED</div>
                    <div class="result-text">
                        Excellent! The student shows strong indicators for passing the final examination.
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            st.balloons()
            
        else:
            st.markdown("""
                <div class="result-card supp-card">
                    <div class="result-icon">⚠️</div>
                    <div class="result-title" style="color: #E74C3C;">SUPPLEMENTARY LIKELY</div>
                    <div class="result-text">
                        The student may need additional support and could require a supplementary examination.
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Display Input Summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📋 Analysis Summary")
        
        col_m1, col_m2, col_m3 = st.columns(3)
        
        with col_m1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{ca}/40</div>
                    <div class="metric-label">CA Score</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_m2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{study_hours}h</div>
                    <div class="metric-label">Study Hours</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col_m3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{int(learning_rate*100)}%</div>
                    <div class="metric-label">Learning Rate</div>
                </div>
            """, unsafe_allow_html=True)

# ---------------------------------
# Footer
# ---------------------------------
st.markdown("""
    <div class="footer">
        <p style="font-size: 1.1rem; margin-bottom: 0.5rem;">
            🎯 <strong>Machine Learning Academic Project</strong>
        </p>
        <p style="font-size: 0.9rem; opacity: 0.8;">
            Student Performance Prediction System | Powered by Advanced AI
        </p>
    </div>
""", unsafe_allow_html=True)