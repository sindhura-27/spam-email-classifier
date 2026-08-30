import joblib
import re

model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


ham_email = """
Subject: Project Meeting

Hi team,

Our project meeting is scheduled for tomorrow at 10 AM.
Please review the project report before the meeting.

Regards,
Project Team
"""

spam_email = """
Subject: Congratulations! You have won a prize.

You have been selected as a lucky winner.
Click here immediately to claim your cash reward.
This offer expires today.
"""


for name, email in [
    ("HAM TEST", ham_email),
    ("SPAM TEST", spam_email)
]:

    processed = clean_text(email)
    features = vectorizer.transform([processed])

    prediction = model.predict(features)[0]
    score = model.decision_function(features)[0]

    print("\n==============================")
    print(name)
    print("Prediction:", "SPAM" if prediction == 1 else "HAM")
    print("Decision score:", score)