# Spam Email Classifier

A Machine Learning based web application that classifies email messages as **Spam** or **Not Spam**.

The project uses Natural Language Processing (NLP) techniques to convert email text into numerical features using **TF-IDF**, followed by a **Support Vector Machine (SVM)** classifier.

---

## Features

- Classifies emails as Spam or Not Spam
- Simple web-based interface
- Text preprocessing and cleaning
- TF-IDF feature extraction
- SVM-based classification
- Naive Bayes and SVM model comparison
- Model evaluation using accuracy, precision, recall and F1-score
- Displays the model decision strength

---

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML
- CSS

---

## Machine Learning Workflow

```text
Email Dataset
      ↓
Data Cleaning
      ↓
Text Preprocessing
      ↓
Train-Test Split
      ↓
TF-IDF Feature Extraction
      ↓
Model Training
      ↓
Naive Bayes & SVM Comparison
      ↓
Final SVM Model
      ↓
Flask Web Application
      ↓
Spam / Not Spam Prediction