
import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_DIR

MODEL_PATH = MODEL_DIR / "best_model.joblib"

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="📘",
    layout="wide"
)

st.title("📘 Student Performance Prediction")
st.write(
    "Estimate a student's final Mathematics grade using academic, "
    "study-habit, family, and extracurricular information."
)

st.info(
    "This application provides an estimated grade based on patterns "
    "in the training dataset. It is not a guaranteed result."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please train the model first.")
    st.stop()


def select_mapped(label, options, mapping, help_text=None):
    selected = st.selectbox(
        label,
        options,
        help=help_text
    )
    return mapping[selected]


with st.form("student_prediction_form"):

    # -------------------------------------------------
    # 1. ACADEMIC INFORMATION
    # -------------------------------------------------

    st.header("1. Academic Information")
    st.caption("Understand the student's educational background.")

    col1, col2 = st.columns(2)

    with col1:
        school = select_mapped(
            "School",
            ["Gabriel Pereira", "Mousinho da Silveira"],
            {
                "Gabriel Pereira": "GP",
                "Mousinho da Silveira": "MS"
            },
            "Select the student's school."
        )

        age = st.slider(
            "Student Age",
            15, 22, 17,
            help="Age of the student in years."
        )

        studytime = select_mapped(
            "Weekly Study Time",
            [
                "Less than 2 hours",
                "2–5 hours",
                "5–10 hours",
                "More than 10 hours"
            ],
            {
                "Less than 2 hours": 1,
                "2–5 hours": 2,
                "5–10 hours": 3,
                "More than 10 hours": 4
            },
            "Approximate weekly time spent studying."
        )

        failures = select_mapped(
            "Past Class Failures",
            [
                "No failures",
                "1 failure",
                "2 failures",
                "3 or more failures"
            ],
            {
                "No failures": 0,
                "1 failure": 1,
                "2 failures": 2,
                "3 or more failures": 4
            },
            "Number of previous class failures. The dataset codes 3 or more as 4."
        )

    with col2:
        reason = select_mapped(
            "Reason for Choosing School",
            [
                "Close to home",
                "School reputation",
                "Course preference",
                "Other reason"
            ],
            {
                "Close to home": "home",
                "School reputation": "reputation",
                "Course preference": "course",
                "Other reason": "other"
            }
        )

        higher = select_mapped(
            "Wants to Pursue Higher Education?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

        paid = select_mapped(
            "Takes Extra Paid Classes?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

        schoolsup = select_mapped(
            "Receives School Educational Support?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

    # -------------------------------------------------
    # 2. STUDY HABITS AND DAILY ROUTINE
    # -------------------------------------------------

    st.divider()
    st.header("2. Study Habits and Daily Activities")
    st.caption("Understand the student's daily routine and study environment.")

    col1, col2 = st.columns(2)

    with col1:
        absences = st.number_input(
            "Number of School Absences",
            min_value=0,
            max_value=100,
            value=0,
            help="Total number of school absences."
        )

        freetime = st.select_slider(
            "Free Time After School",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: {
                1: "Very low",
                2: "Low",
                3: "Moderate",
                4: "High",
                5: "Very high"
            }[x]
        )

        goout = st.select_slider(
            "Social Outings",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: {
                1: "Very low",
                2: "Low",
                3: "Moderate",
                4: "High",
                5: "Very high"
            }[x]
        )

    with col2:
        traveltime = select_mapped(
            "Travel Time to School",
            [
                "Less than 15 minutes",
                "15–30 minutes",
                "30–60 minutes",
                "More than 60 minutes"
            ],
            {
                "Less than 15 minutes": 1,
                "15–30 minutes": 2,
                "30–60 minutes": 3,
                "More than 60 minutes": 4
            }
        )

        internet = select_mapped(
            "Internet Access at Home?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

    # -------------------------------------------------
    # 3. SPORTS AND OTHER ACTIVITIES
    # -------------------------------------------------

    st.divider()
    st.header("3. Sports and Other Activities")
    st.caption("Explore the student's involvement beyond academics.")

    sports = st.radio(
        "Does the student participate in sports?",
        ["Yes", "No"],
        horizontal=True
    )

    if sports == "Yes":
        sports_type = st.multiselect(
            "Which sports does the student participate in?",
            [
                "Cricket",
                "Football",
                "Badminton",
                "Basketball",
                "Volleyball",
                "Athletics",
                "Swimming",
                "Tennis",
                "Chess",
                "Other"
            ]
        )

        sports_hours = st.slider(
            "Hours spent on sports per week",
            min_value=0,
            max_value=30,
            value=3
        )
    else:
        sports_type = []
        sports_hours = 0

    other_activities = st.multiselect(
        "Which other activities does the student participate in?",
        [
            "Music",
            "Dance",
            "Art and Drawing",
            "Debate and Public Speaking",
            "Coding Clubs",
            "Student Clubs",
            "Volunteering",
            "Cultural Events",
            "Reading",
            "Photography",
            "Other Hobbies"
        ]
    )

    extracurricular = st.radio(
        "Does the student participate in school or community events?",
        ["Yes", "No"],
        horizontal=True
    )

    # Dataset has only one extracurricular participation feature.
    activities = (
        "yes"
        if (
            sports == "Yes"
            or len(other_activities) > 0
            or extracurricular == "Yes"
        )
        else "no"
    )

    # -------------------------------------------------
    # 4. FAMILY AND SOCIAL BACKGROUND
    # -------------------------------------------------

    st.divider()
    st.header("4. Family and Social Background")
    st.caption("Understand the student's family and social environment.")

    col1, col2 = st.columns(2)

    with col1:
        sex = select_mapped(
            "Gender",
            ["Female", "Male"],
            {"Female": "F", "Male": "M"}
        )

        address = select_mapped(
            "Home Location",
            ["Urban", "Rural"],
            {"Urban": "U", "Rural": "R"}
        )

        famsize = select_mapped(
            "Family Size",
            ["3 or fewer members", "More than 3 members"],
            {
                "3 or fewer members": "LE3",
                "More than 3 members": "GT3"
            }
        )

        Pstatus = select_mapped(
            "Parents' Living Status",
            ["Living together", "Living apart"],
            {"Living together": "T", "Living apart": "A"}
        )

        famrel = st.select_slider(
            "Family Relationship Quality",
            options=[1, 2, 3, 4, 5],
            value=4,
            format_func=lambda x: {
                1: "Very bad",
                2: "Bad",
                3: "Average",
                4: "Good",
                5: "Excellent"
            }[x]
        )

        famsup = select_mapped(
            "Family Educational Support?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

        romantic = select_mapped(
            "Currently in a Romantic Relationship?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

    with col2:
        Medu = select_mapped(
            "Mother's Education",
            [
                "No education",
                "Primary education",
                "5th–9th grade",
                "Secondary education",
                "Higher education"
            ],
            {
                "No education": 0,
                "Primary education": 1,
                "5th–9th grade": 2,
                "Secondary education": 3,
                "Higher education": 4
            }
        )

        Fedu = select_mapped(
            "Father's Education",
            [
                "No education",
                "Primary education",
                "5th–9th grade",
                "Secondary education",
                "Higher education"
            ],
            {
                "No education": 0,
                "Primary education": 1,
                "5th–9th grade": 2,
                "Secondary education": 3,
                "Higher education": 4
            }
        )

        Mjob = select_mapped(
            "Mother's Occupation",
            ["Teacher", "Health", "Services", "At home", "Other"],
            {
                "Teacher": "teacher",
                "Health": "health",
                "Services": "services",
                "At home": "at_home",
                "Other": "other"
            }
        )

        Fjob = select_mapped(
            "Father's Occupation",
            ["Teacher", "Health", "Services", "At home", "Other"],
            {
                "Teacher": "teacher",
                "Health": "health",
                "Services": "services",
                "At home": "at_home",
                "Other": "other"
            }
        )

        guardian = select_mapped(
            "Main Guardian",
            ["Mother", "Father", "Other"],
            {
                "Mother": "mother",
                "Father": "father",
                "Other": "other"
            }
        )

        nursery = select_mapped(
            "Attended Nursery School?",
            ["Yes", "No"],
            {"Yes": "yes", "No": "no"}
        )

    # -------------------------------------------------
    # 5. HEALTH AND WELL-BEING
    # -------------------------------------------------

    st.divider()
    st.header("5. Health and Well-being")
    st.caption("Understand the student's general health and wellness.")

    health = st.select_slider(
        "Current Health Status",
        options=[1, 2, 3, 4, 5],
        value=3,
        format_func=lambda x: {
            1: "Very poor",
            2: "Poor",
            3: "Average",
            4: "Good",
            5: "Very good"
        }[x]
    )

    # -------------------------------------------------
    # SUBMIT
    # -------------------------------------------------

    st.divider()

    submitted = st.form_submit_button(
        "Predict Mathematics Grade",
        use_container_width=True
    )


# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "health": health,
        "absences": absences
    }])

    try:
        prediction = float(model.predict(input_data)[0])
        prediction = max(0, min(20, prediction))

        st.divider()
        st.header("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Estimated Mathematics Grade",
                f"{prediction:.2f} / 20"
            )

        with col2:
            st.metric(
                "Sports Hours per Week",
                sports_hours
            )

        st.progress(int(round(prediction / 20 * 100)))

        st.caption(
            "The prediction is an estimate generated by the trained "
            "machine-learning model, not a guaranteed examination result."
        )

        with st.expander("View Submitted Student Information"):
            st.dataframe(input_data, use_container_width=True)

            st.write("**Sports selected:**",
                     ", ".join(sports_type) if sports_type else "None")

            st.write(
                "**Other activities:**",
                ", ".join(other_activities)
                if other_activities else "None"
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.warning(
            "Check that the model was retrained using exactly the "
            "28 features supplied by this application."
        )
