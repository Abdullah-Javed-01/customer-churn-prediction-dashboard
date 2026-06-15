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

Customers are classified into:

- Low Risk
- Medium Risk
- High Risk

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

## Business Impact

### Estimated Monthly Revenue at Risk

**$139,130.85**

### Key Churn Drivers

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

### High-Risk Customer Characteristics

- Low tenure
- Electronic Check users
- Fiber Optic subscribers
- Low customer value
- Lower support engagement
- Short-term customers

---

## Bonus Features Implemented

### Streamlit Dashboard

Interactive dashboard for:

- Dataset exploration
- Visualization analysis
- SHAP explainability
- Business insights
- Weekly reports

### SHAP Explainability

Provides model transparency by explaining:

- Feature influence on predictions
- Global feature importance
- Churn decision drivers

### Automated Weekly Prediction Pipeline

Generates automated weekly churn monitoring reports.

### Email Report Generation

Automatically sends generated reports via email.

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

## How to Run (Visual Studio Code)

### Step 1: Open Project in VS Code

Open the project folder in Visual Studio Code.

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

### Step 5: Run Weekly Prediction Pipeline

```bash
python weekly_pipeline.py
```

### Step 6: Run Email Report Generation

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