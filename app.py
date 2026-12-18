
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# Configure the application
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Apply custom CSS styling
st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #12344d;
}

.subtitle {
    font-size: 17px;
    color: #607080;
}

div.stButton > button {
    background-color: #087f8c;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #065f6b;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# Load the dataset
@st.cache_data
def load_dataset():
    return pd.read_csv("heart.csv")


# Train the machine learning model
@st.cache_resource
def train_model(data):

    X = data.drop("HeartDisease", axis=1)
    y = data["HeartDisease"]

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, X_test, y_test, predictions, accuracy


# Load data and train the model
try:
    df = load_dataset()
    model, X_test, y_test, predictions, accuracy = train_model(df)

except Exception as error:
    st.error(f"Error loading dataset: {error}")
    st.stop()


# Sidebar navigation
st.sidebar.title("❤️ HeartCare")

st.sidebar.write("Machine Learning System")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Heart Disease Prediction",
        "Dataset Overview",
        "Data Visualization",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational Machine Learning Project"
)


# HOME PAGE
if menu == "Home":

    st.markdown(
        '<p class="main-title">Heart Disease Prediction System</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Machine Learning Based Prediction Dashboard</p>',
        unsafe_allow_html=True
    )

    st.image(
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d",
        use_container_width=True
    )

    st.subheader("Welcome to HeartCare")

    st.write("""
    This application demonstrates a machine learning system
    that analyzes heart-related dataset features and generates
    a binary classification prediction.

    The application uses a Random Forest classification model
    trained on the Heart Disease dataset.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        len(df)
    )

    col2.metric(
        "Total Features",
        df.shape[1] - 1
    )

    col3.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.subheader("How It Works")

    st.write("""
    1. Load the heart disease dataset.
    2. Preprocess the dataset.
    3. Train the Random Forest model.
    4. Enter example feature values.
    5. Generate a model prediction.
    6. Evaluate model performance.
    """)

    st.warning(
        "This project is for educational purposes only. "
        "It is not a clinically validated medical diagnostic tool."
    )


# PREDICTION PAGE
elif menu == "Heart Disease Prediction":

    st.title("Heart Disease Prediction")

    st.write(
        "Enter the following example values to generate a model prediction."
    )

    st.info(
        "Use sample or synthetic information only, not real patient records."
    )

    with st.form("prediction_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=45
            )

            sex = st.selectbox(
                "Sex",
                sorted(df["Sex"].dropna().unique())
            )

            chest_pain = st.selectbox(
                "Chest Pain Type",
                sorted(df["ChestPainType"].dropna().unique())
            )

            resting_bp = st.number_input(
                "Resting Blood Pressure",
                min_value=0,
                max_value=300,
                value=120
            )

            cholesterol = st.number_input(
                "Cholesterol",
                min_value=0,
                max_value=1000,
                value=200
            )

        with col2:

            fasting_bs = st.selectbox(
                "Fasting Blood Sugar",
                [0, 1]
            )

            resting_ecg = st.selectbox(
                "Resting ECG",
                sorted(df["RestingECG"].dropna().unique())
            )

            max_hr = st.number_input(
                "Maximum Heart Rate",
                min_value=0,
                max_value=300,
                value=150
            )

            exercise_angina = st.selectbox(
                "Exercise Angina",
                sorted(df["ExerciseAngina"].dropna().unique())
            )

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=-5.0,
                max_value=10.0,
                value=0.0,
                step=0.1
            )

            st_slope = st.selectbox(
                "ST Slope",
                sorted(df["ST_Slope"].dropna().unique())
            )

        submit = st.form_submit_button(
            "Predict Heart Disease",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame([{
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope
        }])

        result = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        st.subheader("Prediction Result")

        if result == 1:

            st.error(
                "Model Output: Class 1"
            )

            st.write(
                "The model assigned this example to the "
                "HeartDisease = 1 dataset class."
            )

        else:

            st.success(
                "Model Output: Class 0"
            )

            st.write(
                "The model assigned this example to the "
                "HeartDisease = 0 dataset class."
            )

        st.metric(
            "Model Probability for Predicted Class",
            f"{max(probabilities) * 100:.2f}%"
        )

        st.caption(
            "This is a model probability, not a medical risk estimate."
        )

        with st.expander("View Input Information"):
            st.dataframe(input_data, use_container_width=True)

        st.warning(
            "This prediction is not a medical diagnosis. "
            "Consult a qualified healthcare professional for "
            "health concerns."
        )


# DATASET OVERVIEW PAGE
elif menu == "Dataset Overview":

    st.title("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        df.shape[0]
    )

    col2.metric(
        "Total Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )


# DATA VISUALIZATION PAGE
elif menu == "Data Visualization":

    st.title("Data Visualization")

    st.subheader("Heart Disease Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.countplot(
        data=df,
        x="HeartDisease",
        ax=ax
    )

    ax.set_title("Heart Disease Class Distribution")

    ax.set_xlabel("Heart Disease (0 or 1)")

    ax.set_ylabel("Number of Records")

    st.pyplot(fig)

    st.subheader("Age Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=df,
        x="Age",
        kde=True,
        ax=ax
    )

    ax.set_title("Age Distribution")

    st.pyplot(fig)

    st.subheader("Cholesterol Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=df,
        x="Cholesterol",
        kde=True,
        ax=ax
    )

    ax.set_title("Cholesterol Distribution")

    st.pyplot(fig)

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=np.number
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    st.pyplot(fig)


# MODEL PERFORMANCE PAGE
elif menu == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results of the Random Forest model."
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_xlabel("Predicted Values")

    ax.set_ylabel("Actual Values")

    st.pyplot(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# ABOUT PROJECT PAGE
elif menu == "About Project":

    st.title("About This Project")

    st.write("""
    HeartCare is a machine learning demonstration project
    developed using Python and Streamlit.

    The project uses the Heart Disease dataset to demonstrate
    data preprocessing, classification, prediction, and model evaluation.
    """)

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Matplotlib",
        "Seaborn",
        "Scikit-learn",
        "Streamlit"
    ]

    for technology in technologies:
        st.write("•", technology)

    st.subheader("Machine Learning Algorithm")

    st.write("""
    Random Forest Classifier is used for the prediction demonstration.

    It combines multiple decision trees to generate a classification result.
    """)

    st.subheader("Project Conclusion")

    st.write("""
    This project demonstrates a complete machine learning workflow,
    including dataset loading, preprocessing, model training,
    prediction, and performance evaluation.
    """)


# Application footer
st.divider()

st.caption(
    "HeartCare | Machine Learning Educational Project | Python and Streamlit"
)
