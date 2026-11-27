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

---

## Dataset

The project uses the SpamAssassin public email dataset for training and evaluation.

The dataset contains both spam and legitimate (ham) email messages.

After preprocessing, the dataset contains 5,329 usable email records.

---

## Model Performance

Two machine learning algorithms were evaluated:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Naive Bayes | 98.03% | 99.69% | 94.08% | 96.80% |
| SVM | 99.62% | 99.70% | 99.11% | 99.41% |

The SVM model was selected as the final model because it achieved the best overall performance.

---

## Project Structure

```text
Spam_Email_Classifier/
│
├── templates/
│   └── index.html
│
├── app.py
├── app_test.py
├── clean_data.py
├── model_debug.py
├── preprocess_data.py
├── test_model.py
├── train_model.py
├── validate_model.py
│
├── spam_assassin.csv
├── spam_assassin_cleaned.csv
├── spam_assassin_processed.csv
│
├── spam_classifier_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── .gitignore
└── README.md