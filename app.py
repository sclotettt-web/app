import streamlit as st  # Streamlit is used to build the web app interface. We use 'st' as an alias for simplicity.
import sqlite3  # sqlite3 lets us create and query a local database where student exam history is stored.
import pandas as pd  # pandas is used to handle and display data in table format.
import numpy as np  # numpy is used for numerical operations in the ML model.
from sklearn.linear_model import LinearRegression  # LinearRegression is the ML model used to predict study hours needed.
from sklearn.preprocessing import PolynomialFeatures  # PolynomialFeatures adds complexity to the regression model.
import plotly.express as px  # plotly is used to create interactive charts for data visualization.
import plotly.graph_objects as go  # graph_objects gives us more control over plotly chart layouts.
from pathlib import Path  # Path ensures file paths work on any operating system (Mac, Windows, Linux).
import requests  # requests is used to call the OpenAI API to generate the personalized study plan text.
import json  # json is used to parse the API response from OpenAI.
from datetime import datetime  # datetime is used to handle and display current date/time info.

# ─── HOW TO RUN THIS APP ────────────────────────────────────────────────────
# 1. Install dependencies:  pip install streamlit pandas numpy scikit-learn plotly requests
# 2. Run the app:           streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

# ─── PAGE CONFIGURATION ──────────────────────────────────────────────────────
# This sets the browser tab title, icon, and page layout. Must be called first.
st.set_page_config(
    page_title="StudySmarter – HSG Study Planner",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="auto"
)

# ─── CUSTOM CSS STYLING ──────────────────────────────────────────────────────
# We inject custom CSS to give the app a clean, modern look with HSG-inspired green color.
st.markdown("""
<style>
    /* Main background and font */
    .main { background-color: #f8f9fa; }

    /* Top header banner */
    .hero-banner {
        background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 60%, #40916c 100%);
        color: white;
        padding: 2.5rem 2rem 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .hero-banner h1 { font-size: 2.4rem; margin-bottom: 0.3rem; }
    .hero-banner p  { font-size: 1.05rem; opacity: 0.88; margin: 0; }

    /* Section card styling */
    .section-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        border-left: 4px solid #2d6a4f;
    }
    .section-card h3 { color: #1a472a; margin-top: 0; }

    /* Metric boxes */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    .metric-box {
        flex: 1;
        min-width: 120px;
        background: #e9f5ee;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-box .value { font-size: 1.8rem; font-weight: 700; color: #1a472a; }
    .metric-box .label { font-size: 0.8rem; color: #555; margin-top: 0.2rem; }

    /* Priority badge colors */
    .priority-high   { color: #c0392b; font-weight: 700; }
    .priority-medium { color: #e67e22; font-weight: 700; }
    .priority-low    { color: #27ae60; font-weight: 700; }

    /* Sidebar styling */
    .css-1d391kg { background-color: #f0f7f4; }

    /* Streamlit button override */
    div.stButton > button {
        background-color: #2d6a4f;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
    }
    div.stButton > button:hover { background-color: #1a472a; }
</style>
""", unsafe_allow_html=True)

# ─── DATABASE SETUP ──────────────────────────────────────────────────────────
# We use SQLite (a lightweight local database) to store:
#   - past exam records entered by the student
# The database file is created in the same folder as this script.

DB_PATH = Path(__file__).parent / "studysmarter.db"

@st.cache_resource  # Cache the database connection so it is only opened once per session.
def get_db():
    """Opens the SQLite database and returns a connection. Creates tables if they don't exist."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS exam_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            course      TEXT NOT NULL,
            credits     INTEGER NOT NULL,
            hours_studied REAL NOT NULL,
            grade       REAL NOT NULL,
            curve       REAL DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    return conn

# Open DB connection at startup
conn = get_db()

# ─── DATABASE HELPER FUNCTIONS ───────────────────────────────────────────────

def save_exam(course, credits, hours, grade, curve):
    """Inserts one exam record into the database."""
    conn.execute(
        "INSERT INTO exam_history (course, credits, hours_studied, grade, curve) VALUES (?,?,?,?,?)",
        (course, credits, hours, grade, curve)
    )
    conn.commit()

def load_all_exams():
    """Loads all past exam records from the database and returns a pandas DataFrame."""
    rows = conn.execute(
        "SELECT id, course, credits, hours_studied, grade, curve FROM exam_history ORDER BY id DESC"
    ).fetchall()
    return pd.DataFrame(rows, columns=["ID", "Course", "Credits", "Hours Studied", "Grade", "Curve"])

def delete_exam(exam_id):
    """Deletes a single exam record by its ID."""
    conn.execute("DELETE FROM exam_history WHERE id=?", (exam_id,))
    conn.commit()

# ─── MACHINE LEARNING FUNCTIONS ──────────────────────────────────────────────

def train_efficiency_model(df):
    """
    Trains a Linear Regression model on past exam data.
    Input features: hours_studied, curve (grade bonus from curve)
    Target: final grade
    Returns: trained model and PolynomialFeatures transformer.
    Falls back to rule-based logic if not enough data (< 3 records).
    """
    if len(df) < 3:
        return None, None  # Not enough data for ML

    X = df[["Hours Studied", "Curve"]].values  # Feature matrix
    y = df["Grade"].values                      # Target variable

    # Use polynomial features (degree=2) to capture non-linear relationships
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)
    return model, poly

def predict_hours_needed(model, poly, current_grade, target_grade, curve=0):
    """
    Given a trained model, predicts how many study hours the student
    needs to reach their target grade from their current grade.
    Uses a search: tries different hour values and picks the one
    that gives the closest predicted grade to the target.
    """
    if model is None:
        # Rule-based fallback: if no ML model, use a simple formula
        gap = max(0, target_grade - current_grade)
        return round(gap * 4.5, 1)  # Rough estimate: 4.5 hours per grade point

    best_hours = 5.0
    best_diff = float("inf")
    for h in np.arange(1, 80, 0.5):  # Test from 1 to 80 hours in 0.5 steps
        X_test = poly.transform([[h, curve]])
        predicted = model.predict(X_test)[0]
        diff = abs(predicted - target_grade)
        if diff < best_diff:
            best_diff = diff
            best_hours = h
    return round(best_hours, 1)

def compute_priority_score(credit_weight, grade_gap, difficulty, weeks_left):
    """
    Computes a priority score for each course the student is currently taking.
    Higher score = should study this first.
    Formula considers: grade gap to target, credit weight, difficulty, and urgency (weeks left).
    """
    if weeks_left <= 0:
        weeks_left = 0.5  # Avoid division by zero

    urgency = 1 / weeks_left  # Less time left → higher urgency
    score = (grade_gap * 0.4) + (credit_weight * 0.3) + (difficulty * 0.2) + (urgency * 0.1)
    return round(score, 3)

# ─── OPENAI API FUNCTION ─────────────────────────────────────────────────────

def generate_study_plan_text(courses_data, weekly_hours, api_key):
    """
    Calls the OpenAI API (GPT-3.5-turbo) to generate a human-readable study plan.
    The ML model outputs numbers; the API turns them into friendly advice.
    Requires the student to enter their own OpenAI API key.
    Returns the generated plan as a string.
    """
    # Build a prompt summarising the student's situation
    course_summary = "\n".join([
        f"- {c['name']}: target grade {c['target']}, estimated {c['hours']} study hours needed, priority: {c['priority']}"
        for c in courses_data
    ])
    prompt = f"""You are an academic advisor for a university student.
Based on the following course data, write a concise and motivating weekly study plan.
The student has {weekly_hours} hours available per week.

Courses:
{course_summary}

Give practical advice: which course to focus on first, how to split the hours, and one study tip per course. Keep it under 300 words."""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 500,
        "temperature": 0.7
    }
    try:
        response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=body, timeout=20)
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"(API call failed: {e}. The study plan numbers above are still valid.)"

# ─── SIDEBAR NAVIGATION ──────────────────────────────────────────────────────
# Streamlit's sidebar lets users switch between the app's different sections.

with st.sidebar:
    st.markdown("## 📚 StudySmarter")
    st.markdown("*HSG Study Planner*")
    st.markdown("---")
    page = st.radio(
        "Navigate to:",
        ["🏠 Home", "📝 Log Past Exam", "📊 My Exam History", "🎯 Study Planner", "💡 Get Study Plan (AI)"],
        index=0
    )
    st.markdown("---")
    st.caption("FCS · Group Project 2026")

# ─── PAGE: HOME ──────────────────────────────────────────────────────────────

if page == "🏠 Home":
    # Hero banner at the top
    st.markdown("""
    <div class="hero-banner">
        <h1>📚 StudySmarter</h1>
        <p>Your personalized HSG study planner — powered by your own data & machine learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Welcome! Here's what this app does:")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="section-card">
            <h3>📝 Log Your Past Exams</h3>
            <p>Enter grades, hours studied, and exam curves from previous semesters. The more data you add, the smarter the predictions become.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="section-card">
            <h3>🤖 ML Predictions</h3>
            <p>Our regression model learns from YOUR exam history to predict how many hours you need to reach your target grade.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="section-card">
            <h3>🎯 Course Priority</h3>
            <p>Enter this semester's courses and we'll rank them by effort-to-impact ratio — so you always study what matters most first.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="section-card">
            <h3>💡 AI Study Plan</h3>
            <p>Connect your OpenAI key and get a personalized, human-readable weekly study plan based on all your data.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("👈 Use the sidebar to get started. Start by logging at least 3 past exams to enable the ML model!")

    # Show a quick overview of how many exams are already in the database
    df = load_all_exams()
    st.markdown("---")
    st.markdown(f"**Exams logged so far:** {len(df)}")
    if len(df) >= 3:
        st.success("✅ You have enough data for the ML model to make predictions!")
    else:
        remaining = 3 - len(df)
        st.warning(f"⚠️ Log {remaining} more exam(s) to unlock ML predictions.")

# ─── PAGE: LOG PAST EXAM ─────────────────────────────────────────────────────

elif page == "📝 Log Past Exam":
    st.markdown("## 📝 Log a Past Exam")
    st.markdown("Enter information from a completed exam. This builds the database the ML model trains on.")

    with st.form("exam_form"):
        st.markdown("### Exam Details")

        col1, col2 = st.columns(2)
        with col1:
            course_name  = st.text_input("Course Name", placeholder="e.g. Microeconomics")
            credits      = st.number_input("Credits (ECTS)", min_value=1, max_value=12, value=3)
            hours_studied= st.number_input("Hours You Studied", min_value=0.0, max_value=500.0, value=20.0, step=0.5)
        with col2:
            grade        = st.number_input("Final Grade (1–6)", min_value=1.0, max_value=6.0, value=4.5, step=0.25,
                                           help="Swiss grading: 6 is best, 4 is pass")
            curve        = st.number_input("Curve / Bonus Points Added (0 if none)", min_value=0.0, max_value=2.0,
                                           value=0.0, step=0.1,
                                           help="If the professor curved the grades, enter by how much (e.g. 0.3)")

        submitted = st.form_submit_button("💾 Save Exam Record", use_container_width=True)

    if submitted:
        if not course_name.strip():
            st.error("Please enter a course name.")
        else:
            save_exam(course_name.strip(), credits, hours_studied, grade, curve)
            st.success(f"✅ Saved exam record for **{course_name}**!")
            st.balloons()

# ─── PAGE: EXAM HISTORY ──────────────────────────────────────────────────────

elif page == "📊 My Exam History":
    st.markdown("## 📊 My Exam History")
    df = load_all_exams()

    if df.empty:
        st.info("No exams logged yet. Go to **📝 Log Past Exam** to add your first record.")
    else:
        # Summary metrics at the top
        avg_grade = df["Grade"].mean()
        avg_hours = df["Hours Studied"].mean()
        total_records = len(df)

        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-box">
                <div class="value">{total_records}</div>
                <div class="label">Exams Logged</div>
            </div>
            <div class="metric-box">
                <div class="value">{avg_grade:.2f}</div>
                <div class="label">Avg Grade</div>
            </div>
            <div class="metric-box">
                <div class="value">{avg_hours:.1f}h</div>
                <div class="label">Avg Study Hours</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Scatter plot: hours studied vs grade
        st.markdown("### Hours Studied vs. Grade")
        fig = px.scatter(
            df, x="Hours Studied", y="Grade",
            size="Credits", color="Course",
            title="Your Exam Performance",
            labels={"Hours Studied": "Hours Studied", "Grade": "Grade (1–6)"},
            template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig.update_layout(yaxis=dict(range=[0, 6.5]), height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Bar chart: average grade per course
        if len(df["Course"].unique()) > 1:
            st.markdown("### Average Grade by Course")
            avg_by_course = df.groupby("Course")["Grade"].mean().reset_index()
            fig2 = px.bar(
                avg_by_course, x="Course", y="Grade",
                title="Average Grade per Course",
                labels={"Grade": "Avg Grade"},
                template="plotly_white",
                color="Grade",
                color_continuous_scale="Greens"
            )
            fig2.update_layout(yaxis=dict(range=[0, 6.5]), height=350)
            st.plotly_chart(fig2, use_container_width=True)

        # Data table with delete option
        st.markdown("### All Records")
        st.dataframe(df.drop(columns=["ID"]), use_container_width=True)

        st.markdown("### Delete a Record")
        delete_id = st.selectbox("Select record ID to delete", df["ID"].tolist())
        if st.button("🗑️ Delete Selected Record"):
            delete_exam(delete_id)
            st.success("Record deleted.")
            st.rerun()

# ─── PAGE: STUDY PLANNER ─────────────────────────────────────────────────────

elif page == "🎯 Study Planner":
    st.markdown("## 🎯 Study Planner")
    st.markdown("Enter your **current semester's courses**. We'll use your past exam data to predict study hours and rank your priorities.")

    df_history = load_all_exams()

    # Train the ML model on historical data
    model, poly = train_efficiency_model(df_history)

    if model is not None:
        st.success("✅ ML model trained on your exam history!")
    else:
        st.warning(f"⚠️ Not enough past exams for ML ({len(df_history)}/3 logged). Using rule-based estimates instead.")

    st.markdown("---")
    st.markdown("### Add Your Current Courses")

    # Use session state to store the list of current courses during the session
    if "current_courses" not in st.session_state:
        st.session_state.current_courses = []

    with st.form("course_form"):
        st.markdown("**Course Details**")
        col1, col2, col3 = st.columns(3)
        with col1:
            c_name       = st.text_input("Course Name", placeholder="e.g. Statistics")
            c_credits    = st.number_input("Credits (ECTS)", min_value=1, max_value=12, value=3)
        with col2:
            c_current    = st.number_input("Current Grade / Expected", min_value=1.0, max_value=6.0, value=4.0, step=0.25)
            c_target     = st.number_input("Target Grade", min_value=1.0, max_value=6.0, value=5.0, step=0.25)
        with col3:
            c_difficulty = st.slider("Difficulty (1=easy, 5=hard)", 1, 5, 3)
            c_weeks      = st.number_input("Weeks Until Exam", min_value=1, max_value=20, value=6)
            c_curve      = st.number_input("Expected Curve (0 if none)", min_value=0.0, max_value=2.0, value=0.0, step=0.1)

        add_course = st.form_submit_button("➕ Add Course", use_container_width=True)

    if add_course and c_name.strip():
        st.session_state.current_courses.append({
            "name": c_name.strip(), "credits": c_credits,
            "current": c_current, "target": c_target,
            "difficulty": c_difficulty, "weeks": c_weeks, "curve": c_curve
        })
        st.success(f"Added **{c_name}**")

    # Clear all courses button
    if st.session_state.current_courses and st.button("🗑️ Clear All Courses"):
        st.session_state.current_courses = []
        st.rerun()

    # Display results if courses have been added
    if st.session_state.current_courses:
        st.markdown("---")
        st.markdown("### 📋 Your Course Plan")

        results = []
        for c in st.session_state.current_courses:
            grade_gap  = max(0, c["target"] - c["current"])  # How far from target?
            hours_pred = predict_hours_needed(model, poly, c["current"], c["target"], c["curve"])
            priority   = compute_priority_score(c["credits"], grade_gap, c["difficulty"], c["weeks"])
            results.append({
                "Course": c["name"],
                "Credits": c["credits"],
                "Current": c["current"],
                "Target": c["target"],
                "Grade Gap": round(grade_gap, 2),
                "Predicted Hours": hours_pred,
                "Priority Score": priority,
                "Weeks Left": c["weeks"]
            })

        results_df = pd.DataFrame(results).sort_values("Priority Score", ascending=False)
        results_df["Rank"] = range(1, len(results_df) + 1)

        # Add priority label for readability
        def get_label(rank, total):
            if rank <= max(1, total // 3):
                return "🔴 HIGH"
            elif rank <= max(2, 2 * total // 3):
                return "🟡 MEDIUM"
            else:
                return "🟢 LOW"

        results_df["Priority"] = results_df["Rank"].apply(lambda r: get_label(r, len(results_df)))

        st.dataframe(
            results_df[["Rank", "Course", "Credits", "Current", "Target", "Predicted Hours", "Priority"]],
            use_container_width=True
        )

        # Bar chart of predicted hours
        st.markdown("### ⏱️ Predicted Study Hours per Course")
        fig3 = px.bar(
            results_df, x="Course", y="Predicted Hours",
            color="Priority Score", color_continuous_scale="RdYlGn_r",
            title="How many hours do you need per course?",
            template="plotly_white"
        )
        fig3.update_layout(height=380)
        st.plotly_chart(fig3, use_container_width=True)

        # Store for AI page
        st.session_state.results_df = results_df

# ─── PAGE: AI STUDY PLAN ─────────────────────────────────────────────────────

elif page == "💡 Get Study Plan (AI)":
    st.markdown("## 💡 AI-Generated Study Plan")
    st.markdown("Uses the OpenAI API to convert your ML predictions into a personalized, human-readable study plan.")

    if "results_df" not in st.session_state or st.session_state.results_df is None:
        st.warning("⚠️ Please go to **🎯 Study Planner** first and add your current courses.")
    else:
        df_results = st.session_state.results_df
        st.markdown("### Based on your course planner results:")
        st.dataframe(
            df_results[["Course", "Credits", "Predicted Hours", "Priority"]],
            use_container_width=True
        )

        st.markdown("---")
        weekly_hours = st.number_input(
            "How many hours can you study per week?",
            min_value=1, max_value=80, value=20, step=1
        )

        api_key = st.text_input(
            "Your OpenAI API Key",
            type="password",
            help="Your key is only used for this request and is never stored. Get one at platform.openai.com"
        )

        if st.button("🚀 Generate My Study Plan", use_container_width=True):
            if not api_key.strip():
                st.error("Please enter your OpenAI API key.")
            else:
                courses_data = [
                    {
                        "name": row["Course"],
                        "target": row["Target"],
                        "hours": row["Predicted Hours"],
                        "priority": row["Priority"]
                    }
                    for _, row in df_results.iterrows()
                ]
                with st.spinner("Generating your personalized study plan..."):
                    plan_text = generate_study_plan_text(courses_data, weekly_hours, api_key.strip())

                st.markdown("---")
                st.markdown("### 📋 Your Personalized Study Plan")
                st.markdown(
                    f'<div class="section-card"><p style="white-space:pre-wrap;">{plan_text}</p></div>',
                    unsafe_allow_html=True
                )
                st.download_button(
                    label="📥 Download Study Plan as .txt",
                    data=plan_text,
                    file_name=f"study_plan_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
