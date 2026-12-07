
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="College Admission Predictor",
    page_icon="🎓",
    layout="centered"
)

# ==========================
# SIDEBAR MENU
# ==========================

st.sidebar.title("🎓 College Admission System")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Main Menu",
    [
        "📝 Admission Prediction",
        "📊 Model Accuracy",
        "📁 Dataset",
        "📄 Project Report"
    ]
)

# ==========================
# MAIN TITLE
# ==========================

st.title("🎓 College Admission Prediction System")
st.markdown("---")

# ==========================
# LOAD DATASET
# ==========================

try:
    df = pd.read_csv("colleges.csv")
    df.columns = df.columns.str.strip()

except FileNotFoundError:
    st.error("colleges.csv file not found!")
    st.stop()

# ==========================
# CHECK DATASET
# ==========================

required_columns = [
    "10th Marks",
    "12th Marks",
    "Entrance Exam Score",
    "Status"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.write(df.columns.tolist())
    st.stop()

# ==========================
# DATA CLEANING
# ==========================

numeric_columns = [
    "10th Marks",
    "12th Marks",
    "Entrance Exam Score"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["Status"] = df["Status"].astype(str).str.strip()

df["Status_Encoded"] = df["Status"].str.lower().map({
    "admitted": 1,
    "not admitted": 0
})

df = df.dropna(
    subset=numeric_columns + ["Status_Encoded"]
)

if len(df) < 5:
    st.error("Not enough valid dataset records to train the model.")
    st.stop()

if df["Status_Encoded"].nunique() < 2:
    st.error("Dataset must contain both Admitted and Not Admitted records.")
    st.stop()

# ==========================
# MODEL TRAINING
# ==========================

X = df[
    [
        "10th Marks",
        "12th Marks",
        "Entrance Exam Score"
    ]
]

y = df["Status_Encoded"].astype(int)

class_counts = y.value_counts()

if class_counts.min() < 2:
    st.error("At least 2 records are required for each admission status.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
) * 100

# ==========================
# NEAREST COLLEGES
# ==========================

college_locations = {

    "Ahmedabad": [
        ("Nirma University", "12 km"),
        ("LDCE", "3 km"),
        ("VGEC", "12 km"),
        ("Silver Oak University", "15 km"),
        ("Indus University", "15 km"),
        ("LJ University", "8 km")
    ],

    "Anand": [
        ("BVM", "3 km"),
        ("GCET", "3 km"),
        ("CHARUSAT", "23 km"),
        ("DDU", "22 km")
    ],

    "Gandhinagar": [
        ("PDEU", "10 km"),
        ("DAIICT", "8 km"),
        ("GEC Gandhinagar", "5 km")
    ],

    "Vadodara": [
        ("Parul University", "15 km"),
        ("MSU", "2 km")
    ],

    "Surat": [
        ("SVNIT", "5 km"),
        ("VNSGU", "8 km")
    ],

    "Rajkot": [
        ("Marwadi University", "10 km"),
        ("Atmiya University", "8 km"),
        ("RK University", "12 km")
    ],

    "Nadiad": [
        ("DDU", "2 km"),
        ("BVM", "22 km"),
        ("CHARUSAT", "15 km")
    ],

    "Vallabh Vidyanagar": [
        ("GCET", "1 km"),
        ("BVM", "1 km"),
        ("DDU", "22 km"),
        ("CHARUSAT", "23 km")
    ],

    "Changa": [
        ("CHARUSAT", "2 km")
    ],

    "Mehsana": [
        ("Ganpat University", "10 km")
    ]
}

# ==========================
# MENU 1: ADMISSION PREDICTION
# ==========================

if menu == "📝 Admission Prediction":

    st.header("📝 Student Details")

    col1, col2 = st.columns(2)

    with col1:

        tenth = st.number_input(
            "10th Marks",
            0.0,
            100.0,
            60.0
        )

        twelfth = st.number_input(
            "12th Marks",
            0.0,
            100.0,
            60.0
        )

        entrance = st.number_input(
            "Entrance Exam Score",
            0.0,
            100.0,
            60.0
        )

    with col2:

        category = st.selectbox(
            "Category",
            ["General", "OBC", "SC", "ST", "EWS"]
        )

        location = st.selectbox(
            "Location",
            [
                "Ahmedabad",
                "Anand",
                "Gandhinagar",
                "Vadodara",
                "Surat",
                "Rajkot",
                "Nadiad",
                "Vallabh Vidyanagar",
                "Changa",
                "Mehsana"
            ]
        )

        preferred_stream = st.selectbox(
            "Preferred Stream",
            [
                "Computer Science Engineering",
                "Information Technology",
                "Mechanical Engineering",
                "Civil Engineering",
                "Electrical Engineering",
                "Electronics Engineering"
            ]
        )

    st.markdown("---")

    # ==========================
    # PREDICTION BUTTON
    # ==========================

    if st.button(
        "🎯 Predict Admission",
        use_container_width=True
    ):

        user_data = pd.DataFrame({
            "10th Marks": [tenth],
            "12th Marks": [twelfth],
            "Entrance Exam Score": [entrance]
        })

        prediction = model.predict(user_data)[0]

        # Academic Average

        academic_average = (
            tenth + twelfth
        ) / 2

        # Admission Probability

        probability = (
            (tenth * 0.30) +
            (twelfth * 0.40) +
            (entrance * 0.30)
        )

        probability = min(probability, 100)

        # Overall Average

        avg_score = (
            tenth + twelfth + entrance
        ) / 3

        # ==========================
        # BELOW 50% RULE
        # ==========================

        if academic_average < 50:

            prediction = 0
            probability = min(probability, 40)

            college = "No Recommended College"

        else:

            if avg_score >= 95:
                college = "DAIICT"

            elif avg_score >= 90:
                college = "PDEU"

            elif avg_score >= 85:
                college = "Nirma University"

            elif avg_score >= 80:
                college = "DDU"

            elif avg_score >= 75:
                college = "BVM"

            elif avg_score >= 70:
                college = "CHARUSAT"

            elif avg_score >= 65:
                college = "GCET"

            else:
                college = "Parul University"

        # ==========================
        # RESULT
        # ==========================

        st.markdown("---")

        st.subheader("🎓 Prediction Result")

        if academic_average < 50:

            st.error("❌ Admission Difficult")

            st.warning(
                f"10th + 12th Average = "
                f"{academic_average:.2f}% "
                "(Below Required 50%)"
            )

        else:

            if prediction == 1:
                st.success("✅ Admission Possible")
            else:
                st.error("❌ Admission Difficult")

        st.write(
            f"🏫 Recommended College: **{college}**"
        )

        st.write(
            f"📚 Preferred Stream: **{preferred_stream}**"
        )

        st.write(
            f"🏷 Category: **{category}**"
        )

        st.write(
            f"📍 Location: **{location}**"
        )

        # ==========================
        # ADMISSION PROBABILITY
        # ==========================

        st.markdown("---")

        st.subheader("📊 Admission Probability")

        st.metric(
            "Admission Possibility",
            f"{probability:.2f}%"
        )

        st.progress(int(probability))

        # ==========================
        # PIE CHART
        # ==========================

        st.subheader("🥧 Admission Possibility Chart")

        remaining = 100 - probability

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            [probability, remaining],
            labels=[
                f"Admission Possibility\n{probability:.2f}%",
                f"Remaining\n{remaining:.2f}%"
            ],
            autopct="%1.1f%%",
            colors=["#28a745", "#d3d3d3"],
            startangle=90,
            explode=(0.05, 0),
            shadow=True,
            textprops={
                "fontsize": 10,
                "fontweight": "bold"
            }
        )

        ax.set_title(
            "Student Admission Probability",
            fontsize=14,
            fontweight="bold"
        )

        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

        # ==========================
        # NEAREST COLLEGES
        # ==========================

        st.markdown("---")

        st.subheader("📍 Nearest Colleges")

        nearby = college_locations.get(location, [])

        if nearby:

            for college_name, distance in nearby:

                st.write(
                    f"✅ {college_name} - {distance}"
                )

        else:

            st.info("No nearby college information available.")

# ==========================
# MENU 2: MODEL ACCURACY
# ==========================

elif menu == "📊 Model Accuracy":

    st.header("📊 Model Accuracy Dashboard")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Model Accuracy",
            f"{accuracy:.2f}%"
        )

    with col2:

        st.metric(
            "Total Test Records",
            len(y_test)
        )

    st.markdown("---")

    st.subheader("🤖 Model Information")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Number of Estimators: 100")
    st.write("Training Data: 80%")
    st.write("Testing Data: 20%")

    st.write(f"Training Records: {len(X_train)}")
    st.write(f"Testing Records: {len(X_test)}")

    st.subheader("📈 Model Performance Chart")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.bar(
        ["Accuracy", "Remaining"],
        [accuracy, 100 - accuracy],
        color=["green", "lightgray"]
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage")
    ax.set_title("Random Forest Model Accuracy")

    st.pyplot(fig)
    plt.close(fig)


# ==========================
# MENU 3: DATASET
# ==========================

elif menu == "📁 Dataset":

    st.header("📁 College Admission Dataset")

    st.write(
        "View the student admission dataset used for model training."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Records",
            len(df)
        )

    with col2:

        st.metric(
            "Total Columns",
            len(df.columns)
        )

    with col3:

        st.metric(
            "Valid Records",
            len(X)
        )

    st.markdown("---")

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("📌 Dataset Columns")

    st.write(df.columns.tolist())

    st.subheader("📊 Dataset Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("⬇️ Download Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Dataset CSV",
        data=csv,
        file_name="college_admission_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )

# ==========================
# MENU 4: PROJECT REPORT
# ==========================

elif menu == "📄 Project Report":

    st.header("📄 College Admission Prediction Project Report")

    st.markdown("---")

    st.subheader("1. Project Introduction")

    st.write("""
    The College Admission Prediction System is a machine
    learning-based application that predicts the admission
    possibility of students based on their academic performance
    and entrance examination scores.
    """)

    st.subheader("2. Project Objectives")

    st.write("""
    - Predict college admission possibilities.
    - Calculate admission probability.
    - Recommend colleges based on student scores.
    - Display nearby colleges.
    - Analyze machine learning model accuracy.
    - Display and download the dataset.
    """)

    st.subheader("3. Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - Matplotlib
    - Scikit-learn
    - Machine Learning
    """)

    st.subheader("4. Machine Learning Algorithm")

    st.write("""
    Random Forest Classifier is used for admission prediction.

    Input Features:

    1. 10th Marks
    2. 12th Marks
    3. Entrance Exam Score

    Output:

    - Admitted
    - Not Admitted
    """)

    st.subheader("5. Project Modules")

    st.write("""
    **Admission Prediction:**
    Predicts admission possibility and displays a pie chart.

    **Model Accuracy:**
    Displays model performance and admission statistics.

    **Dataset:**
    Displays dataset records, statistics, and CSV download.

    **Project Report:**
    Displays project objectives, technologies, and methodology.
    """)

    st.subheader("6. Model Performance")

    st.metric(
        "Current Model Accuracy",
        f"{accuracy:.2f}%"
    )

    st.subheader("7. Conclusion")

    st.write("""
    This project provides an interactive platform for students
    to estimate their college admission possibilities.

    It combines machine learning and data visualization to
    support the college selection process.

    Predictions are estimates based on the supplied dataset
    and do not guarantee actual admission.
    """)

    st.markdown("---")

    st.subheader("👨‍💻 Project Developer")

    st.success("Developed By: Vishal Rathod")

# ==========================
# FOOTER
# ==========================

st.markdown("---")

st.caption(
    "🎓 College Admission Prediction System | "
    "Developed By Vishal Rathod"
)
