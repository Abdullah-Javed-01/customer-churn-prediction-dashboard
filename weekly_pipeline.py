import pandas as pd
from datetime import datetime

print("=" * 50)
print("WEEKLY CHURN RISK SUMMARY GENERATOR")
print("=" * 50)

# Load latest predictions

predictions = pd.read_csv(
    "outputs/predictions/churn_predictions.csv"
)

# Summary statistics

total_customers = len(predictions)

high_risk = (
    predictions["Risk_Category"] == "High"
).sum()

medium_risk = (
    predictions["Risk_Category"] == "Medium"
).sum()

low_risk = (
    predictions["Risk_Category"] == "Low"
).sum()

# Create report

report = f"""
WEEKLY CHURN MONITORING REPORT

Generated On:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Total Customers Reviewed:
{total_customers}

Risk Distribution

High Risk Customers:
{high_risk}

Medium Risk Customers:
{medium_risk}

Low Risk Customers:
{low_risk}
"""

# Save report

filename = (
    f"outputs/reports/weekly_report_"
    f"{datetime.now().strftime('%Y%m%d')}.txt"
)

with open(filename, "w") as f:
    f.write(report)

print(report)

print("\nWeekly risk-summary report generated successfully.")