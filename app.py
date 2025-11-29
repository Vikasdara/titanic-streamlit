import streamlit as st
import pandas as pd
import joblib

st.title("Titanic Survival Prediction App")

# Load saved logistic regression model
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    return model

model = load_model()

st.subheader("Enter Passenger Information")

# ---------- USER INPUTS ----------

PassengerId = st.number_input("Passenger ID", min_value=1, value=1)
Pclass = st.selectbox("Passenger Class", [1, 2, 3])

Sex = st.selectbox("Sex", ["male", "female"])
Sex = 1 if Sex == "female" else 0

Age = st.number_input("Age", min_value=0, max_value=100, value=30)

SibSp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
Parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)

Fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=50.0)

Embarked = st.selectbox("Embarked", ["S", "C", "Q"])
embarked_encoding = {"C": 0, "Q": 1, "S": 2}
Embarked = embarked_encoding[Embarked]

# Create a dataframe for prediction
input_data = pd.DataFrame({
    "PassengerId": [PassengerId],
    "Pclass": [Pclass],
    "Sex": [Sex],
    "Age": [Age],
    "SibSp": [SibSp],
    "Parch": [Parch],
    "Fare": [Fare],
    "Embarked": [Embarked]
})

# ---------- PREDICTION ----------
if st.button("Predict Survival"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"The model predicts the passenger **SURVIVES** with probability {proba:.4f}")
    else:
        st.error(f"The model predicts the passenger **DOES NOT SURVIVE** with probability {1-proba:.4f}")
