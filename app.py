import streamlit as st
import joblib
import re


# -----------------------------------
# Load trained model
# -----------------------------------

model = joblib.load("ticket_classifier.pkl")


# -----------------------------------
# Text cleaning
# -----------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -----------------------------------
# Priority detection
# -----------------------------------

def detect_priority(text):

    urgent_keywords = [
        "urgent",
        "emergency",
        "critical",
        "down",
        "outage",
        "not working",
        "cannot access",
        "unable to access",
        "immediately",
        "as soon as possible"
    ]

    text = text.lower()

    for keyword in urgent_keywords:
        if keyword in text:
            return "URGENT"

    return "NORMAL"


# -----------------------------------
# Page configuration
# -----------------------------------

st.set_page_config(
    page_title="AI Ticket Categorizer",
    page_icon="🎫"
)


# -----------------------------------
# Application title
# -----------------------------------

st.title("🎫 AI Support Ticket Categorizer")

st.write(
    "Automatically classify incoming support tickets "
    "into Billing, Technical, HR, or General."
)

st.divider()


# -----------------------------------
# Ticket input
# -----------------------------------

subject = st.text_input(
    "Ticket Subject",
    placeholder="Example: Payment failed"
)

body = st.text_area(
    "Ticket Body",
    placeholder="Enter the ticket message here..."
)


# -----------------------------------
# Classification
# -----------------------------------

if st.button("Categorize Ticket", type="primary"):

    # Check for empty ticket
    if len((subject + body).strip()) < 10:

        st.warning(
            "Please provide more information about the ticket."
        )

    else:

        # -----------------------------------
        # Combine subject and body
        # -----------------------------------

        ticket_text = subject + " " + body


        # -----------------------------------
        # Detect priority
        # -----------------------------------

        priority = detect_priority(ticket_text)


        # -----------------------------------
        # Clean text
        # -----------------------------------

        cleaned_ticket = clean_text(ticket_text)


        # -----------------------------------
        # Predict category
        # -----------------------------------

        prediction = model.predict(
            [cleaned_ticket]
        )[0]


        # -----------------------------------
        # Calculate probabilities
        # -----------------------------------

        probabilities = model.predict_proba(
            [cleaned_ticket]
        )[0]

        confidence = max(probabilities)


        # -----------------------------------
        # Confidence threshold
        # -----------------------------------

        CONFIDENCE_THRESHOLD = 0.60


        # -----------------------------------
        # Display classification result
        # -----------------------------------

        st.divider()

        st.subheader("Classification Result")


        if confidence >= CONFIDENCE_THRESHOLD:

            st.success(
                f"Department: {prediction}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

            st.info(
                "✅ Ticket automatically assigned."
            )

        else:

            st.warning(
                "⚠️ Needs human review"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

            st.info(
                "The model is not sufficiently confident "
                "to automatically assign this ticket."
            )


        # -----------------------------------
        # Priority result
        # -----------------------------------

        if priority == "URGENT":

            st.error(
                "🚨 Priority: URGENT"
            )

        else:

            st.info(
                "Priority: NORMAL"
            )


        # -----------------------------------
        # Category probabilities
        # -----------------------------------

        st.subheader(
            "Category Probabilities"
        )

        for department, probability in zip(
            model.classes_,
            probabilities
        ):

            st.write(
                f"**{department}** — "
                f"{probability:.2%}"
            )

            st.progress(
                float(probability)
            )