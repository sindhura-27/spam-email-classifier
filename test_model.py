import joblib
import re
from email import policy
from email.parser import Parser


def extract_email_content(raw_email):
    try:
        message = Parser(policy=policy.default).parsestr(str(raw_email))

        subject = message.get("subject", "") or ""
        body_parts = []

        if message.is_multipart():
            for part in message.walk():
                if part.get_content_type() == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        pass
        else:
            try:
                body_parts.append(message.get_content())
            except Exception:
                pass

        body = " ".join(body_parts)
        combined_text = f"{subject} {body}"

        if not combined_text.strip():
            combined_text = str(raw_email)

        return combined_text

    except Exception:
        return str(raw_email)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Load saved model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# Test emails
test_emails = [
    """Subject: Congratulations! You have won a $1,000 cash prize.
    You have been selected as a lucky winner. Click the link below immediately
    to claim your reward. This offer expires today.""",

    """Subject: Project Meeting Tomorrow
    Hi team,
    Our project meeting is scheduled for tomorrow at 10 AM.
    Please review the attached report before the meeting.
    Regards,
    Project Team""",

    """Subject: Urgent Account Verification Required
    Your account has been selected for verification. Click here immediately
    to confirm your account and receive your reward.""",

    """Subject: Internship Interview Schedule
    Dear Afshan,
    Your interview has been scheduled for Monday at 10 AM.
    Please join the meeting using the link provided in the invitation.
    Regards,
    HR Team"""
]
# Apply the SAME preprocessing used during training
processed_emails = []

for email in test_emails:
    extracted = extract_email_content(email)
    cleaned = clean_text(extracted)
    processed_emails.append(cleaned)


# Convert using the saved TF-IDF vectorizer
email_features = vectorizer.transform(processed_emails)

# Predict
predictions = model.predict(email_features)


for email, prediction in zip(test_emails, predictions):

    print("\nEmail:", email)

    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")