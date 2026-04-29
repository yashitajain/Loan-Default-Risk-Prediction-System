# Loan-Default-Risk-Prediction-System
# 💳 AI-Powered Fraud Detection System

An end-to-end AI application that combines **machine learning (XGBoost)** with **LLM-based explanations** to detect and interpret fraudulent financial transactions.

---

## 🚀 Overview

This project goes beyond traditional fraud detection models by integrating:

* **Predictive modeling** (fraud classification)
* **Explainable AI** (feature importance + SHAP)
* **LLM reasoning layer** (human-readable explanations)
* **Interactive UI** (Streamlit app)

👉 The goal is not just to detect fraud, but to **explain decisions in a business-friendly way**.

---

## 🧠 Key Features

* 🔍 Fraud prediction using **XGBoost**
* ⚖️ Handles class imbalance using **SMOTE / class weighting**
* 📊 Model evaluation with **PR-AUC, ROC-AUC, Precision-Recall**
* 🧩 Feature engineering for financial risk signals
* 🧠 AI explanation layer using LLM (OpenAI)
* 💻 Interactive Streamlit interface for real-time predictions

---

## 🏗️ Architecture

```
User Input → Preprocessing → ML Model → Prediction
                                      ↓
                               LLM Explanation
                                      ↓
                             Streamlit UI Output
```

---

## 📊 Model Details

### Models Tried:

* Logistic Regression (baseline)
* Random Forest
* XGBoost (final model)

### Final Model:

* **XGBoost Classifier**
* Optimized using:

  * Feature engineering
  * Class imbalance handling
  * Threshold tuning

### Evaluation Metrics:

* PR-AUC (primary metric due to imbalance)
* ROC-AUC
* Precision / Recall tradeoff

---

## 🧪 Feature Engineering

Key engineered features include:

* Loan-to-income ratio
* Financial stress indicators
* Credit history features
* Log-transformed transaction amount

Feature selection was refined using:

* Feature importance (XGBoost)
* Correlation analysis
* Iterative model comparison

---

## 🤖 AI Explanation Layer

LLM is used to convert model predictions into:

* Risk reasoning
* Key contributing factors
* Actionable recommendations

Example output:

> “This transaction is high risk due to elevated debt-to-income ratio, high interest rate, and large loan amount relative to income.”

---

## 💻 Streamlit App

### Run locally:

```bash
streamlit run app.py
```

### Features:

* Input financial details
* Get fraud prediction
* View AI-generated explanation

---

## 📁 Project Structure

```
fraud_ai_app/
│
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── feature_columns.json
│
├── app.py
├── notebook/
│   └── fraud_model.ipynb
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/fraud-ai-app.git
cd fraud-ai-app

pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

---

## 📈 Business Impact

* Improves fraud detection recall
* Reduces manual review effort
* Provides explainable AI for decision-making
* Bridges gap between ML models and business users

---

## 🧠 What I Learned

* Handling imbalanced datasets effectively
* Trade-offs between precision and recall
* Importance of feature selection vs feature quantity
* Building production-style ML + AI systems
* Integrating LLMs for explainability

---

## 🚀 Future Improvements

* Deploy API using FastAPI
* Add real-time data pipeline
* Enhance explanation using SHAP + LLM hybrid
* Add user authentication and logging

---

## 👩‍💻 Author

Yashita Jain
Data Analyst → AI Engineer (in progress)

---

## ⭐ If you found this useful

Give it a star ⭐ and feel free to connect!
