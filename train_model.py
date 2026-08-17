import pandas as pd
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("tickets.csv")

print("Dataset loaded successfully")
print("Total tickets:", len(df))

print("\nCategory distribution:")
print(df["category"].value_counts())


# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Combine subject and body
df["text"] = (
    df["subject"].fillna("") + " " +
    df["body"].fillna("")
)

# Clean combined text
df["text"] = df["text"].apply(clean_text)


# Features and labels
X = df["text"]
y = df["category"]


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# Create machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000
        )
    )
])


# Train the model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")


# Make predictions on test data
y_pred = model.predict(X_test)


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)


print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"\nAccuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

print("\nConfusion Matrix:")
print("Labels:", model.classes_)
print(cm)


# Save model
joblib.dump(model, "ticket_classifier.pkl")

print("\nModel saved successfully!")

# -----------------------------------
# Test on unseen tickets
# -----------------------------------

new_tickets = [
    "My bank account was charged but the payment is still showing as pending.",
    "The application closes whenever I try to open the dashboard.",
    "I want to know how many vacation days I have left.",
    "How can I contact your customer support team?",
    "I was charged twice for the same subscription."
]


print("\n" + "=" * 50)
print("UNSEEN TICKET PREDICTIONS")
print("=" * 50)


for ticket in new_tickets:

    cleaned_ticket = clean_text(ticket)

    prediction = model.predict([cleaned_ticket])[0]

    probabilities = model.predict_proba([cleaned_ticket])[0]

    confidence = max(probabilities)

    print("\nTicket:")
    print(ticket)

    print("Predicted Category:", prediction)

    print(f"Confidence: {confidence:.2%}")