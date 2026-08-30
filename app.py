from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load trained model and TF-IDF vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Decision threshold for SVM
THRESHOLD = 0.5


def clean_text(text):
    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"\S+@\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    email_text = ""
    decision_score = None

    if request.method == "POST":

        email_text = request.form.get(
            "email_text",
            ""
        ).strip()

        if email_text:

            processed_text = clean_text(
                email_text
            )

            if processed_text:

                features = vectorizer.transform(
                    [processed_text]
                )

                decision_score = float(
                    model.decision_function(
                        features
                    )[0]
                )

                if decision_score >= THRESHOLD:
                    prediction = "SPAM"
                else:
                    prediction = "NOT SPAM"

    return render_template(
        "index.html",
        prediction=prediction,
        decision_score=decision_score,
        email_text=email_text
    )


if __name__ == "__main__":
    app.run(debug=True)