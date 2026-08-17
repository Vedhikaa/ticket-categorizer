# 🎫 AI Support Ticket Categorizer

A lightweight NLP-based support ticket classification system that automatically routes incoming support tickets into four departments:

- Billing
- Technical
- HR
- General

The system uses the ticket subject and body as input and performs real-time classification using TF-IDF features and Logistic Regression.

## 🚀 Features

- Text preprocessing and cleaning
- TF-IDF text vectorization
- Logistic Regression classification
- Accuracy, precision, recall and F1-score evaluation
- Real-time ticket classification
- Confidence score for every prediction
- Automatic human-review fallback for low-confidence predictions
- Urgent/Normal priority tagging
- Category probability breakdown
- Streamlit-based live demo

## 🛠️ Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib

## 🧠 Approach

The ticket subject and body are combined and cleaned before being converted into numerical features using TF-IDF. A Logistic Regression classifier is then used to predict the ticket category.

Logistic Regression was selected because it is efficient for sparse text features, works well for text classification, and provides class probabilities that can be used for confidence-based routing.

## 📊 Model Evaluation

The model achieved an accuracy of **91.67%** on the held-out test set.

Precision, recall and F1-score were also evaluated to understand category-level performance and identify misclassifications.

## 🧩 Edge Case Handling

The system handles uncertain predictions using a confidence threshold.

- **Confidence ≥ 60%** → Ticket is automatically assigned
- **Confidence < 60%** → Ticket is flagged for human review

This prevents uncertain predictions from being automatically routed to the wrong department.

For example, if the model predicts Billing with only 39.87% confidence, the system does not automatically assign the ticket and instead displays:

> ⚠️ Needs human review

## ⭐ Bonus Features

### 🎯 Confidence Score

The application displays the probability associated with each category and shows the highest probability as the prediction confidence.

Example:

```text
Billing — 52.77%
General — 15.80%
HR — 15.87%
Technical — 15.55%
