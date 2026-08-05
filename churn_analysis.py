import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import shap

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# CREATE FOLDERS
# =====================================================

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("outputs/predictions", exist_ok=True)

print("=" * 60)
print("CUSTOMER CHURN ANALYSIS PROJECT")
print("=" * 60)

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\nDataset Loaded Successfully")
print("Shape:", df.shape)

# =====================================================
# DATA CLEANING
# =====================================================

print("\nCleaning Data...")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# =====================================================
# SUMMARY STATISTICS
# =====================================================

summary_stats = df.describe(include="all")

summary_stats.to_csv(
    "outputs/reports/summary_statistics.csv"
)

print("\nSummary statistics saved.")

# =====================================================
# EDA VISUALIZATIONS
# =====================================================

print("\nGenerating Visualizations...")

# ---------------------------
# Churn Distribution
# ---------------------------

plt.figure(figsize=(6,4))

sns.countplot(
    x="Churn",
    data=df
)

plt.title("Customer Churn Distribution")

plt.tight_layout()

plt.savefig(
    "outputs/charts/churn_distribution.png"
)

plt.close()

# ---------------------------
# Contract vs Churn
# ---------------------------

plt.figure(figsize=(8,5))

sns.countplot(
    x="Contract",
    hue="Churn",
    data=df
)

plt.title("Contract Type vs Churn")

plt.tight_layout()

plt.savefig(
    "outputs/charts/contract_vs_churn.png"
)

plt.close()

# ---------------------------
# Payment Method vs Churn
# ---------------------------

plt.figure(figsize=(10,5))

sns.countplot(
    x="PaymentMethod",
    hue="Churn",
    data=df
)

plt.xticks(rotation=30)

plt.title("Payment Method vs Churn")

plt.tight_layout()

plt.savefig(
    "outputs/charts/payment_method_vs_churn.png"
)

plt.close()

# ---------------------------
# Monthly Charges Distribution
# ---------------------------

plt.figure(figsize=(8,5))

sns.histplot(
    df["MonthlyCharges"],
    kde=True
)

plt.title("Monthly Charges Distribution")

plt.tight_layout()

plt.savefig(
    "outputs/charts/monthly_charges_distribution.png"
)

plt.close()

# =====================================================
# OUTLIER ANALYSIS
# =====================================================

print("\nPerforming Outlier Analysis...")

# Monthly Charges Boxplot
plt.figure(figsize=(8,4))

sns.boxplot(x=df["MonthlyCharges"])

plt.title("Monthly Charges Outlier Analysis")

plt.tight_layout()

plt.savefig(
    "outputs/charts/monthly_charges_boxplot.png"
)

plt.close()

# Total Charges Boxplot
plt.figure(figsize=(8,4))

sns.boxplot(x=df["TotalCharges"])

plt.title("Total Charges Outlier Analysis")

plt.tight_layout()

plt.savefig(
    "outputs/charts/total_charges_boxplot.png"
)

plt.close()

# =====================================================
# FEATURE ENGINEERING
# =====================================================

print("\nCreating Features...")

df["RevenuePerMonth"] = (
    df["TotalCharges"] /
    (df["tenure"] + 1)
)

df["LongTermCustomer"] = (
    df["tenure"] > 24
).astype(int)

df["ElectronicCheckUser"] = (
    df["PaymentMethod"] == "Electronic check"
).astype(int)

support_cols = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport"
]

df["SupportCount"] = (
    df[support_cols] == "Yes"
).sum(axis=1)

stream_cols = [
    "StreamingTV",
    "StreamingMovies"
]

df["StreamingCount"] = (
    df[stream_cols] == "Yes"
).sum(axis=1)

df["HighSpender"] = (
    df["MonthlyCharges"] >
    df["MonthlyCharges"].median()
).astype(int)

# =====================================================
# CUSTOMER SEGMENTATION
# =====================================================

print("\nCreating Customer Segments...")

df["CustomerValue"] = (
    df["MonthlyCharges"] * 0.4 +
    df["tenure"] * 0.6
)

q1 = df["CustomerValue"].quantile(0.33)
q2 = df["CustomerValue"].quantile(0.66)

def segment(x):

    if x <= q1:
        return "Low Value"

    elif x <= q2:
        return "Medium Value"

    else:
        return "High Value"

df["Segment"] = df["CustomerValue"].apply(segment)

plt.figure(figsize=(7,4))

sns.countplot(
    x="Segment",
    data=df
)

plt.title("Customer Segmentation")

plt.tight_layout()

plt.savefig(
    "outputs/charts/customer_segmentation.png"
)

plt.close()

# =====================================================
# REVENUE TREND
# =====================================================

revenue_trend = (
    df.groupby("tenure")["MonthlyCharges"]
    .mean()
)

plt.figure(figsize=(8,5))

revenue_trend.plot()

plt.title("Revenue Trend by Tenure")

plt.xlabel("Tenure")
plt.ylabel("Average Monthly Charges")

plt.tight_layout()

plt.savefig(
    "outputs/charts/revenue_trend.png"
)

plt.close()

# =====================================================
# CORRELATION HEATMAP
# =====================================================

corr_df = df.copy()

for col in corr_df.select_dtypes(include="object").columns:
    corr_df[col] = (
        corr_df[col]
        .astype("category")
        .cat.codes
    )

plt.figure(figsize=(14,10))

sns.heatmap(
    corr_df.corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "outputs/charts/correlation_heatmap.png"
)

plt.close()

# =====================================================
# PREPARE DATA FOR ML
# =====================================================

print("\nPreparing ML Data...")

df_ml = df.copy()

df_ml.drop(
    "customerID",
    axis=1,
    inplace=True
)

df_ml = pd.get_dummies(
    df_ml,
    drop_first=True
)

X = df_ml.drop(
    "Churn_Yes",
    axis=1
)

y = df_ml["Churn_Yes"]

print("\nTotal NaNs in dataset:", df_ml.isnull().sum().sum())

nan_cols = df_ml.columns[df_ml.isnull().any()]

if len(nan_cols) > 0:
    print("\nColumns with NaNs:")
    print(df_ml[nan_cols].isnull().sum())
    
X = X.fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# LOGISTIC REGRESSION
# =====================================================

print("\nTraining Logistic Regression...")

lr = LogisticRegression(
    max_iter=2000
)

lr.fit(
    X_train_scaled,
    y_train
)

lr_pred = lr.predict(
    X_test_scaled
)

lr_prob = lr.predict_proba(
    X_test_scaled
)[:,1]

# =====================================================
# RANDOM FOREST
# =====================================================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

rf.fit(
    X_train,
    y_train
)

rf_pred = rf.predict(
    X_test
)

rf_prob = rf.predict_proba(
    X_test
)[:,1]

# =====================================================
# SHAP EXPLAINABILITY
# =====================================================

print("\nGenerating SHAP Explainability...")

explainer = shap.TreeExplainer(rf)

shap_values = explainer.shap_values(X_test)

# Select Churn class (class index 1)
shap_values_class1 = shap_values[:, :, 1]

# ----------------------------
# SHAP Summary Plot
# ----------------------------

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values_class1,
    X_test,
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/charts/shap_summary.png",
    bbox_inches="tight"
)

plt.close()

# ----------------------------
# SHAP Feature Importance
# ----------------------------

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values_class1,
    X_test,
    plot_type="bar",
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/charts/shap_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP charts saved successfully.")

# =====================================================
# MODEL EVALUATION
# =====================================================

def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_prob
):

    results = f"""
========================================
{model_name}
========================================

Accuracy : {accuracy_score(y_true,y_pred):.4f}
Precision: {precision_score(y_true,y_pred):.4f}
Recall   : {recall_score(y_true,y_pred):.4f}
F1 Score : {f1_score(y_true,y_pred):.4f}
ROC-AUC  : {roc_auc_score(y_true,y_prob):.4f}

Classification Report
{classification_report(y_true,y_pred)}

"""

    print(results)

    return results

lr_results = evaluate_model(
    "Logistic Regression",
    y_test,
    lr_pred,
    lr_prob
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_pred,
    rf_prob
)

# =====================================================
# SAVE MODEL REPORT
# =====================================================

with open(
    "outputs/reports/model_results.txt",
    "w"
) as f:

    f.write(lr_results)
    f.write(rf_results)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    "outputs/reports/feature_importance.csv",
    index=False
)

# =====================================================
# FEATURE IMPORTANCE CHART
# =====================================================

plt.figure(figsize=(10,6))

top10 = importance.head(10)

sns.barplot(
    x="Importance",
    y="Feature",
    data=top10
)

plt.title("Top 10 Feature Importances")

plt.tight_layout()

plt.savefig(
    "outputs/charts/feature_importance.png"
)

plt.close()

# =====================================================
# RISK CATEGORIZATION
# =====================================================

risk_levels = []

for p in lr_prob:

    if p < 0.30:
        risk_levels.append("Low")

    elif p < 0.70:
        risk_levels.append("Medium")

    else:
        risk_levels.append("High")

predictions = pd.DataFrame({

    "Actual_Churn": y_test.values,
    "Predicted_Probability": lr_prob,
    "Risk_Category": risk_levels

})

predictions.to_csv(
    "outputs/predictions/churn_predictions.csv",
    index=False
)

# =====================================================
# REVENUE IMPACT
# =====================================================

monthly_charges_churned = (
    df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()
)

# =====================================================
# BUSINESS INSIGHTS REPORT
# =====================================================

top_features = importance.head(10)

with open(
    "outputs/reports/business_insights.txt",
    "w"
) as report:

    report.write(
        "CUSTOMER CHURN BUSINESS INSIGHTS\n\n"
    )

    report.write(
        f"Potential Monthly Revenue Loss: {monthly_charges_churned:.2f}\n\n"
    )

    report.write(
        "Top Random Forest Predictive Features:\n"
    )

    report.write(
        top_features.to_string(index=False)
    )

    report.write("\n\n")

    report.write(
        "Key Findings:\n"
    )

    report.write(
        "1. Month-to-month customers have higher churn.\n"
    )

    report.write(
        "2. Low tenure customers are more likely to leave.\n"
    )

    report.write(
        "3. Customers without TechSupport show higher churn.\n"
    )

    report.write(
        "4. Electronic check users show higher churn.\n"
    )

    report.write(
        "5. Higher monthly charges are associated with higher churn.\n"
    )

print("\nProject Completed Successfully!")

print("\nFiles Generated:")

print("Charts -> outputs/charts/")
print("Reports -> outputs/reports/")
print("Predictions -> outputs/predictions/")