import smtplib
from email.message import EmailMessage

# ==========================================
# EMAIL CONFIGURATION
# ==========================================

# Configure email credentials using environment variables

SENDER_EMAIL = "your_email@gmail.com"
SENDER_PASSWORD = "your_app_password"
RECEIVER_EMAIL = "receiver_email@gmail.com"

# ==========================================
# EMAIL CONTENT
# ==========================================

msg = EmailMessage()

msg["Subject"] = "Weekly Customer Churn Report"

msg["From"] = SENDER_EMAIL

msg["To"] = RECEIVER_EMAIL

msg.set_content(
    """
    Weekly Customer Churn Report

    Please find the attached report.

    Generated automatically by the
    Customer Churn Prediction System.
    """
)

# ==========================================
# ATTACH REPORT
# ==========================================

report_path = (
    "outputs/reports/business_insights.txt"
)

with open(report_path, "rb") as f:

    file_data = f.read()

    msg.add_attachment(
        file_data,
        maintype="text",
        subtype="plain",
        filename="business_insights.txt"
    )

# ==========================================
# SEND EMAIL
# ==========================================

with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:

    print("Connecting...")

    smtp.login(
        SENDER_EMAIL.strip(),
        SENDER_PASSWORD.strip()
    )

    print("Logged in successfully")

    smtp.send_message(msg)

    print("Email sent successfully")