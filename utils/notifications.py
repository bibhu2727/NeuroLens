"""
Smart Notification Module
===========================
Sends session summaries via email after each session.

Supports:
- SMTP email notifications (Gmail, Outlook, etc.)
- Console fallback when email is not configured

Configuration is read from environment variables:
- ALERT_EMAIL_FROM: sender email
- ALERT_EMAIL_PASSWORD: sender email app password
- ALERT_EMAIL_TO: recipient email
- ALERT_SMTP_SERVER: SMTP server (default: smtp.gmail.com)
- ALERT_SMTP_PORT: SMTP port (default: 587)
"""

import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime


def send_email_notification(summary: dict, productivity: dict) -> bool:
    """
    Send a session summary via email.

    Reads configuration from environment variables. If not configured,
    prints a console message instead.

    Parameters
    ----------
    summary : dict
        Session summary from SessionTracker.
    productivity : dict
        Productivity score data.

    Returns
    -------
    bool
        True if email was sent successfully, False if skipped/failed.
    """
    email_from = os.environ.get("ALERT_EMAIL_FROM")
    email_password = os.environ.get("ALERT_EMAIL_PASSWORD")
    email_to = os.environ.get("ALERT_EMAIL_TO")
    smtp_server = os.environ.get("ALERT_SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.environ.get("ALERT_SMTP_PORT", "587"))

    if not all([email_from, email_password, email_to]):
        print("[INFO] Email not configured. Set ALERT_EMAIL_FROM, "
              "ALERT_EMAIL_PASSWORD, ALERT_EMAIL_TO env vars to enable.")
        return False

    subject = (
        f"Focus Session Report — Grade: {productivity.get('grade', 'N/A')} "
        f"({productivity.get('score', 0)}/100)"
    )

    body = _format_email_body(summary, productivity)

    try:
        msg = MIMEMultipart("alternative")
        msg["From"] = email_from
        msg["To"] = email_to
        msg["Subject"] = subject

        # Plain text version
        msg.attach(MIMEText(body, "plain"))

        # HTML version
        html_body = _format_email_html(summary, productivity)
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(email_from, email_password)
            server.send_message(msg)

        print(f"[INFO] Session report emailed to {email_to}")
        return True

    except Exception as e:
        print(f"[WARNING] Failed to send email: {e}")
        return False


def _format_email_body(summary: dict, productivity: dict) -> str:
    """Format plain text email body."""
    grade = productivity.get("grade", "N/A")
    score = productivity.get("score", 0)
    feedback = productivity.get("feedback", [])

    lines = [
        "AI Attention & Drowsiness Detection — Session Report",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Productivity Score: {score}/100 ({grade})",
        f"Session Duration: {summary.get('session_duration', 0)}s",
        "",
        "--- Metrics ---",
        f"Total Blinks: {summary.get('total_blinks', 0)}",
        f"Blinks/min: {summary.get('blinks_per_minute', 0)}",
        f"Avg Attention: {summary.get('avg_attention_score', 0)}%",
        f"Focus Percentage: {summary.get('focus_percentage', 0)}%",
        f"Drowsy Episodes: {summary.get('drowsy_episodes', 0)}",
        f"Phone Episodes: {summary.get('phone_episodes', 0)}",
        "",
        "--- Feedback ---",
    ]
    for tip in feedback:
        lines.append(f"• {tip}")

    return "\n".join(lines)


def _format_email_html(summary: dict, productivity: dict) -> str:
    """Format HTML email body with styling."""
    grade = productivity.get("grade", "N/A")
    score = productivity.get("score", 0)
    feedback = productivity.get("feedback", [])
    breakdown = productivity.get("breakdown", {})

    grade_colors = {
        "A": "#38a169", "B": "#3182ce",
        "C": "#d69e2e", "D": "#dd6b20", "F": "#e53e3e"
    }
    grade_color = grade_colors.get(grade[0] if grade else "F", "#718096")

    feedback_html = "".join(f"<li>{tip}</li>" for tip in feedback)

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <div style="background: linear-gradient(135deg, #667eea, #764ba2);
                    padding: 20px; border-radius: 10px; color: white; text-align: center;">
            <h1 style="margin: 0;">Session Report</h1>
            <p style="opacity: 0.9;">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div style="text-align: center; padding: 20px;">
            <div style="display: inline-block; width: 100px; height: 100px;
                        border-radius: 50%; background: {grade_color};
                        line-height: 100px; font-size: 36px; font-weight: bold;
                        color: white;">{grade}</div>
            <p style="font-size: 24px; margin: 10px 0;">{score}/100</p>
        </div>

        <table style="width: 100%; border-collapse: collapse; margin: 20px 0;">
            <tr style="background: #f7fafc;">
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Duration</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('session_duration', 0)}s</b></td>
            </tr>
            <tr>
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Blinks</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('total_blinks', 0)}</b></td>
            </tr>
            <tr style="background: #f7fafc;">
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Avg Attention</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('avg_attention_score', 0)}%</b></td>
            </tr>
            <tr>
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Focus %</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('focus_percentage', 0)}%</b></td>
            </tr>
            <tr style="background: #f7fafc;">
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Drowsy Episodes</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('drowsy_episodes', 0)}</b></td>
            </tr>
            <tr>
                <td style="padding: 10px; border: 1px solid #e2e8f0;">Phone Episodes</td>
                <td style="padding: 10px; border: 1px solid #e2e8f0;"><b>{summary.get('phone_episodes', 0)}</b></td>
            </tr>
        </table>

        <div style="background: #f7fafc; padding: 15px; border-radius: 8px;">
            <h3>💡 Feedback</h3>
            <ul>{feedback_html}</ul>
        </div>

        <p style="text-align: center; color: #a0aec0; margin-top: 20px; font-size: 12px;">
            Generated by AI Attention & Drowsiness Detection System
        </p>
    </body>
    </html>
    """
