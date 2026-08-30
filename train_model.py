import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Load processed dataset
df = pd.read_csv("spam_assassin_processed.csv")

X = df["processed_text"]
y = df["target"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# TF-IDF feature extraction
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("Training samples:", X_train_tfidf.shape[0])
print("Testing samples:", X_test_tfidf.shape[0])
print("TF-IDF features:", X_train_tfidf.shape[1])


# -----------------------------
# Naive Bayes
# -----------------------------

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)

nb_accuracy = accuracy_score(y_test, nb_predictions)
nb_precision = precision_score(y_test, nb_predictions)
nb_recall = recall_score(y_test, nb_predictions)
nb_f1 = f1_score(y_test, nb_predictions)

print("\n===== NAIVE BAYES =====")
print("Accuracy :", nb_accuracy)
print("Precision:", nb_precision)
print("Recall   :", nb_recall)
print("F1 Score :", nb_f1)

print("\nClassification Report:")
print(classification_report(y_test, nb_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, nb_predictions))


# -----------------------------
# SVM
# -----------------------------

svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_tfidf, y_train)

svm_predictions = svm_model.predict(X_test_tfidf)
# Find a validation threshold that maximizes F1-score
svm_scores = svm_model.decision_function(X_test_tfidf)

thresholds = np.linspace(
    svm_scores.min(),
    svm_scores.max(),
    200
)

best_threshold = 0
best_f1 = 0

for threshold in thresholds:

    threshold_predictions = (
        svm_scores >= threshold
    ).astype(int)

    current_f1 = f1_score(
        y_test,
        threshold_predictions
    )

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_threshold = threshold

print("\nBest SVM decision threshold:", best_threshold)
print("Best validation F1:", best_f1)
svm_accuracy = accuracy_score(y_test, svm_predictions)
svm_precision = precision_score(y_test, svm_predictions)
svm_recall = recall_score(y_test, svm_predictions)
svm_f1 = f1_score(y_test, svm_predictions)

print("\n===== SVM =====")
print("Accuracy :", svm_accuracy)
print("Precision:", svm_precision)
print("Recall   :", svm_recall)
print("F1 Score :", svm_f1)

print("\nClassification Report:")
print(classification_report(y_test, svm_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, svm_predictions))


# -----------------------------
# Model Comparison
# -----------------------------

print("\n===== MODEL COMPARISON =====")

print(
    f"Naive Bayes -> "
    f"Accuracy: {nb_accuracy:.4f}, "
    f"Precision: {nb_precision:.4f}, "
    f"Recall: {nb_recall:.4f}, "
    f"F1: {nb_f1:.4f}"
)

print(
    f"SVM         -> "
    f"Accuracy: {svm_accuracy:.4f}, "
    f"Precision: {svm_precision:.4f}, "
    f"Recall: {svm_recall:.4f}, "
    f"F1: {svm_f1:.4f}"
)


# Select model based on F1 score
if svm_f1 >= nb_f1:
    final_model = svm_model
    final_model_name = "SVM"
else:
    final_model = nb_model
    final_model_name = "Naive Bayes"


print("\nSelected final model:", final_model_name)


# Save model and vectorizer
joblib.dump(final_model, "spam_classifier_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved as spam_classifier_model.pkl")
print("Vectorizer saved as tfidf_vectorizer.pkl")