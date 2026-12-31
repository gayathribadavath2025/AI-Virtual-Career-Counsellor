
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="CareerCompass AI",
    page_icon="🎓",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("career_database.csv")

careers = load_data()

careers["combined_text"] = (
    careers["interests"].fillna("") + " " +
    careers["skills"].fillna("") + " " +
    careers["description"].fillna("")
)

vectorizer = TfidfVectorizer(stop_words="english")
career_vectors = vectorizer.fit_transform(
    careers["combined_text"]
)

st.title("🎓 CareerCompass AI")
st.subheader("Discover a career that matches your interests!")

st.write(
    "Tell us about yourself and explore career paths "
    "that may match your interests and skills."
)

st.divider()

with st.form("career_form"):

    st.subheader("Your Student Profile")

    name = st.text_input("Your name")

    interests = st.text_area(
        "What subjects or activities interest you?",
        placeholder="Example: I love coding, AI, design and technology."
    )

    skills = st.text_area(
        "What skills do you currently have?",
        placeholder="Example: Python, C programming, communication."
    )

    submitted = st.form_submit_button(
        "Find My Career Path 🚀"
    )

if submitted:

    if not interests.strip() or not skills.strip():
        st.warning("Please enter both your interests and skills.")

    else:
        student_profile = interests + " " + skills

        student_vector = vectorizer.transform(
            [student_profile]
        )

        scores = cosine_similarity(
            student_vector,
            career_vectors
        ).flatten()

        top_indices = scores.argsort()[::-1][:3]

        st.divider()
        st.header("Your Career Recommendations 🍀")

        if name.strip():
            st.write(f"Hello, {name}! Here are your suggestions.")

        for index in top_indices:
            career = careers.iloc[index]

            with st.container(border=True):
                st.subheader("🎯 " + career["career"])

                st.write(career["description"])

                st.write("**Skills to learn:**")
                st.write(career["learning"])

                st.progress(float(scores[index]))
                st.caption(
                    f"Text similarity: {scores[index] * 100:.1f}%"
                )

        st.info(
            "These are exploratory suggestions based on text similarity, "
            "not a professional assessment or a guarantee of career fit."
        )

st.divider()

st.caption("CareerCompass AI | Your Career Discovery Companion")
