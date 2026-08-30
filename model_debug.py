import joblib


# Load model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


test_emails = [
    """
    Subject: Project Meeting

    Hi team,

    Our project meeting is scheduled for tomorrow at 10 AM.
    Please review the project report before the meeting.

    Regards,
    Project Team
    """,

    """
    Subject: Congratulations! You have won a prize.

    You have been selected as a lucky winner.
    Click the link immediately to claim your cash reward.
    This offer expires today.
    """
]


for email in test_emails:

    features = vectorizer.transform([email.lower()])

    prediction = model.predict(features)[0]
    score = model.decision_function(features)[0]

    print("\n--------------------------------")
    print("Email:")
    print(email.strip())

    print("\nPrediction:",
          "SPAM" if prediction == 1 else "HAM")

    print("Decision score:", score)