import streamlit as st
import pandas as pd
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Dataset",
        "Visualizations",
        "SHAP Explainability",
        "Model Results",
        "Business Insights",
        "Weekly Report"
    ]
)

# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":

    st.title("📊 Customer Churn Analytics Dashboard")

    st.markdown(
        """
        Customer Behavior Analytics & Churn Prediction System
        """
    )

    total_customers = len(df)

    churn_rate = (
        (df["Churn"] == "Yes")
        .mean()
        * 100
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Customers",
            total_customers
        )

    with col2:
        st.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )

    with col3:
        st.metric(
            "Best Model",
            "Logistic Regression"
        )

    st.markdown("---")

    st.subheader("Project Features")

    st.markdown("""
    ✅ Customer Behavior Analytics

    ✅ Feature Engineering

    ✅ Customer Segmentation

    ✅ Churn Prediction

    ✅ Risk Categorization

    ✅ SHAP Explainability

    ✅ Weekly Risk-Summary Report Generator

    ✅ SMTP Email Report Script
    """)

# =====================================================
# DATASET
# =====================================================

elif page == "Dataset":

    st.title("📋 Dataset Overview")

    st.subheader("Dataset Shape")

    st.write(df.shape)

    num_rows = st.slider(
        "Select number of rows",
        min_value=10,
        max_value=len(df),
        value=50
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(num_rows)
    )

    st.subheader("Summary Statistics")

    st.dataframe(
        df.describe()
    )

# =====================================================
# VISUALIZATIONS
# =====================================================

elif page == "Visualizations":

    st.title("📈 Visualizations")

    chart_folder = "outputs/charts"

    charts = [

        "churn_distribution.png",

        "contract_vs_churn.png",

        "payment_method_vs_churn.png",

        "monthly_charges_distribution.png",

        "monthly_charges_boxplot.png",

        "total_charges_boxplot.png",

        "customer_segmentation.png",

        "revenue_trend.png",

        "correlation_heatmap.png",

        "feature_importance.png"
    ]

    for chart in charts:

        path = os.path.join(
            chart_folder,
            chart
        )

        if os.path.exists(path):

            st.subheader(
                chart.replace(
                    ".png",
                    ""
                ).replace(
                    "_",
                    " "
                ).title()
            )

            st.image(
                path,
                use_container_width=True
            )

# =====================================================
# SHAP EXPLAINABILITY
# =====================================================

elif page == "SHAP Explainability":

    st.title("🔍 SHAP Explainability")

    st.markdown("""
    SHAP (SHapley Additive exPlanations) helps explain
    how individual features influence churn predictions.

    Features with larger SHAP values have greater
    influence on the model's decision.
    """)

    shap_summary = (
        "outputs/charts/shap_summary.png"
    )

    shap_importance = (
        "outputs/charts/shap_feature_importance.png"
    )

    if os.path.exists(shap_summary):

        st.subheader("SHAP Summary Plot")

        st.image(
            shap_summary,
            use_container_width=True
        )

    if os.path.exists(shap_importance):

        st.subheader("SHAP Feature Importance")

        st.image(
            shap_importance,
            use_container_width=True
        )

# =====================================================
# MODEL RESULTS
# =====================================================

elif page == "Model Results":

    st.title("🤖 Model Performance")

    file_path = (
        "outputs/reports/model_results.txt"
    )

    if os.path.exists(file_path):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            st.text(
                f.read()
            )

    else:

        st.warning(
            "model_results.txt not found."
        )

# =====================================================
# BUSINESS INSIGHTS
# =====================================================

elif page == "Business Insights":

    st.title("💡 Business Insights")

    file_path = (
        "outputs/reports/business_insights.txt"
    )

    if os.path.exists(file_path):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            st.text(
                f.read()
            )

    else:

        st.warning(
            "business_insights.txt not found."
        )

# =====================================================
# WEEKLY REPORT
# =====================================================

elif page == "Weekly Report":

    st.title("📅 Weekly Churn Report")

    report_folder = (
        "outputs/reports"
    )

    if os.path.exists(report_folder):

        report_files = [

            f for f in os.listdir(
                report_folder
            )

            if f.startswith(
                "weekly_report"
            )
        ]

        if report_files:

            latest_report = sorted(
                report_files
            )[-1]

            st.subheader(
                f"Latest Report: {latest_report}"
            )

            with open(
                os.path.join(
                    report_folder,
                    latest_report
                ),
                "r",
                encoding="utf-8"
            ) as f:

                st.text(
                    f.read()
                )

        else:

            st.warning(
                "No weekly reports found."
            )

    else:

        st.warning(
            "Reports folder not found."
        )