import streamlit as st
import requests
import numpy as np

st.title('💳 AI Fraud Detection System')

loan_amnt = st.number_input("Loan Amount", value=10000)
emp_length = st.number_input("Employment Length", value=10.0)
int_rate = st.number_input("Interest Rate", value=12.0)

if st.button("Analyze Transaction"):
    data = {
        "log_amount": np.log1p(loan_amnt),
        "emp_length": emp_length,
        "int_rate": int_rate,
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"data": data},
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()
    except requests.exceptions.RequestException as exc:
        st.error(f"Could not reach prediction API: {exc}")
        st.stop()
    except ValueError:
        st.error("Prediction API returned a non-JSON response.")
        st.code(response.text[:1000] or "<empty response>")
        st.stop()

    st.subheader("Prediction")
    st.write("Fraud" if result["prediction"] == 1 else "Legit")

    st.subheader("Probability")
    st.write(round(result["probability"], 3))

    st.subheader("AI Explanation")
    st.write(result["explanation"])
