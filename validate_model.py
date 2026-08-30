import pandas as pd
import joblib

from sklearn.model_selection import train_test_split


# Load processed dataset
df = pd.read_csv("spam_assassin_processed.csv")

X = df["processed_text"]
y = df["target"]


# Recreate the same test split used during training
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Load saved model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# Convert test emails to TF-IDF
X_test_tfidf = vectorizer.transform(X_test)

# Predict
predictions = model.predict(X_test_tfidf)


# Show real examples from the test set
results = pd.DataFrame({
    "actual": y_test.values,
    "predicted": predictions
})


print("Real Email Validation")
print("=====================")

print("\nTotal test emails:", len(results))
print("Correct predictions:", (results["actual"] == results["predicted"]).sum())
print("Incorrect predictions:", (results["actual"] != results["predicted"]).sum())


print("\nSample HAM emails:")

ham_samples = X_test[y_test == 0].head(3)

for i, text in enumerate(ham_samples, 1):
    prediction = model.predict(
        vectorizer.transform([text])
    )[0]

    print(f"\nHAM Sample {i}")
    print("Actual: HAM")
    print("Predicted:", "SPAM" if prediction == 1 else "HAM")
    print("Text:", text)


print("\nSample SPAM emails:")

spam_samples = X_test[y_test == 1].head(3)

for i, text in enumerate(spam_samples, 1):
    prediction = model.predict(
        vectorizer.transform([text])
    )[0]

    print(f"\nSPAM Sample {i}")
    print("Actual: SPAM")
    print("Predicted:", "SPAM" if prediction == 1 else "HAM")
    print("Text:", text)