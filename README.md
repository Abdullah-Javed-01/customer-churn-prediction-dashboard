# Customer Behavior Analytics & Churn Prediction Dashboard

## Project Overview

This project analyzes customer behavior patterns and predicts customer churn using machine learning techniques. The objective is to help businesses identify high-risk customers, understand churn drivers, reduce customer attrition, and improve customer retention strategies.

---

## Dataset

**Dataset Used:** IBM Telco Customer Churn Dataset

**Total Customers:** 7043

**Target Variable:** Churn (Yes / No)

---

## Project Objectives

- Analyze customer behavior patterns
- Identify key factors contributing to churn
- Segment customers based on value and spending patterns
- Predict customer churn probability
- Categorize customers into risk groups
- Generate actionable business insights
- Provide automated reporting and visualization

---

## Features Implemented

### Data Analysis

- Dataset loading and inspection
- Missing value handling
- Outlier analysis using boxplots
- Summary statistics generation

### Feature Engineering

- RevenuePerMonth
- CustomerValue
- LongTermCustomer
- SupportCount
- StreamingCount
- ElectronicCheckUser

### Data Visualization

- Churn Distribution
- Contract vs Churn
- Payment Method vs Churn
- Monthly Charges Distribution
- Revenue Trend Analysis
- Customer Segmentation
- Correlation Heatmap
- Feature Importance Analysis
- SHAP Explainability Charts

### Customer Segmentation

Customers are segmented into:

- High Value Customers
- Medium Value Customers
- Low Value Customers

### Risk Categorization

Risk categories are generated from Logistic Regression churn probabilities using
the following thresholds:

- Low Risk: probability below 0.30
- Medium Risk: probability from 0.30 to below 0.70
- High Risk: probability of 0.70 or above

---

## Machine Learning Models

### Model 1: Logistic Regression

**Performance**

- Accuracy: 80.91%
- Precision: 67.44%
- Recall: 54.28%
- F1 Score: 60.15%
- ROC-AUC: 84.62%

### Model 2: Random Forest

**Performance**

- Accuracy: 78.42%
- Precision: 61.74%
- Recall: 49.20%
- F1 Score: 54.76%
- ROC-AUC: 82.43%

### Best Performing Model

**Logistic Regression**

The Logistic Regression model achieved the highest overall performance across all evaluation metrics and was selected as the final churn prediction model.

---

## Business Insights

### Monthly Charges Associated with Churned Customers

**139,130.85**

This value is the sum of monthly charges for customers whose recorded churn
status is `Yes`. It is not a prediction of future revenue loss.

### Top Random Forest Predictive Features

- Total Charges
- Tenure
- Customer Value
- Monthly Charges
- Revenue Per Month
- Fiber Optic Internet Service
- Support Count
- Long-Term Customer Status
- Electronic Check Payment Method
- Contract Type

These features describe predictive importance within the trained Random Forest
model and should not be interpreted as proof of causation.

### Churn-Associated Customer Characteristics

- Month-to-month contracts
- Low tenure
- Electronic-check payments
- Fiber-optic internet service
- Lack of technical support
- Higher monthly charges

---

## Additional Features

### Streamlit Dashboard

An interactive multi-page dashboard for:

- Dataset exploration
- Visualization analysis
- SHAP explainability
- Model-performance review
- Business insights
- Weekly risk-summary reports

### SHAP Explainability

Random Forest SHAP analysis is used to visualize:

- Global feature importance
- Feature-value effects on model output
- Positive and negative influences on churn predictions

### Weekly Risk-Summary Report Generator

`weekly_pipeline.py` reads the saved Logistic Regression predictions and generates
a dated report containing:

- Total customers reviewed
- High-risk customer count
- Medium-risk customer count
- Low-risk customer count

The script summarizes previously generated predictions; it does not retrain the
model or automatically process new weekly customer data.

### SMTP Email Report Script

`send_report.py` provides an SMTP-based script for sending a generated report by
email after the sender credentials and recipient details are configured.

Email delivery is manually triggered by running the script.

---

## Project Structure

```text
Customer_Churn_Project/

├── churn_analysis.py
├── app.py
├── weekly_pipeline.py
├── send_report.py
├── README.md
├── requirements.txt

├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv

└── outputs/
    ├── charts/
    ├── reports/
    └── predictions/
```

---

## Local Setup

### 1. Clone the repository

```powershell
git clone https://github.com/Abdullah-Javed-01/customer-churn-prediction-dashboard.git
cd customer-churn-prediction-dashboard
```

### Step 2: Install Dependencies

Open the VS Code Terminal and run:

```bash
pip install -r requirements.txt
```

### Step 3: Run Data Analysis

```bash
python churn_analysis.py
```

This will:

- Clean the dataset
- Generate visualizations
- Train machine learning models
- Create predictions
- Generate reports

### Step 4: Run Streamlit Dashboard

```bash
streamlit run app.py
```

This will launch the interactive dashboard in your browser.

### Step 5: Run Weekly Risk-Summary Report Generator

```bash
python weekly_pipeline.py
```

### Step 6: Run SMTP Email Report Script

```bash
python send_report.py
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- SHAP
- Streamlit
- SMTP Email Automation

---

## Author

**Abdullah Javed**

Data Analytics Internship Project

June 2026