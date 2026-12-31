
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
st.divider()

st.header("🤖 CareerCompass AI Chatbot")

st.write("Ask me questions about different career paths!")

career_faq = {
    "ai": "AI/ML Engineers build intelligent systems. Learn Python, mathematics and machine learning.",
    "data science": "Data Scientists analyze data. Learn Python, SQL and statistics.",
    "web development": "Web Developers build websites. Learn HTML, CSS and JavaScript.",
    "cybersecurity": "Cybersecurity Analysts protect systems. Learn networking, Linux and security.",
    "cloud": "Cloud Engineers manage cloud infrastructure. Learn Linux, networking and AWS or Azure.",
    "ui ux": "UI/UX Designers create user-friendly designs. Learn Figma and design principles.",
    "software": "Software Developers build applications. Learn C, Python, Java and data structures.",
    "robotics": "Robotics Engineers develop robots. Learn Python, C++ and electronics."
}

question = st.text_input("Ask your career question:")

if st.button("Ask CareerCompass 🤖"):
    if question.strip():
        answer = None

        for keyword, response in career_faq.items():
            if keyword in question.lower():
                answer = response
                break

        if answer:
            st.success(answer)
        else:
            st.info(
                "I can help with AI/ML, Data Science, Web Development, "
                "Cybersecurity, Cloud, UI/UX, Software and Robotics."
            )
            st.divider()

st.header("🗺️ Personalized Career Learning Roadmap")

st.write("Choose a career to explore its learning path.")

career_roadmaps = {
    "AI/ML Engineer": [
        "Learn Python programming",
        "Study mathematics and statistics",
        "Learn NumPy and Pandas",
        "Study Machine Learning",
        "Build a beginner ML project"
    ],
    "Data Scientist": [
        "Learn Python",
        "Study statistics",
        "Learn SQL",
        "Practice data visualization",
        "Build a data analysis project"
    ],
    "Web Developer": [
        "Learn HTML",
        "Learn CSS",
        "Study JavaScript",
        "Learn React basics",
        "Build a responsive website"
    ],
    "Cybersecurity Analyst": [
        "Understand computer networks",
        "Learn Linux fundamentals",
        "Study cybersecurity basics",
        "Explore ethical security concepts",
        "Complete a safe beginner security lab"
    ],
    "Cloud Engineer": [
        "Learn Linux basics",
        "Understand networking",
        "Study cloud computing",
        "Explore AWS or Azure fundamentals",
        "Build a simple cloud project"
    ],
    "UI/UX Designer": [
        "Learn design principles",
        "Study user experience",
        "Learn Figma",
        "Practice wireframing",
        "Create a sample app design"
    ],
    "Software Developer": [
        "Learn C or Python",
        "Study data structures",
        "Practice algorithms",
        "Learn object-oriented programming",
        "Build a software project"
    ],
    "Robotics Engineer": [
        "Learn Python",
        "Study basic electronics",
        "Understand sensors",
        "Learn robotics fundamentals",
        "Build a simulation project"
    ]
}

selected_career = st.selectbox(
    "Select your career:",
    list(career_roadmaps.keys())
)

if st.button("Show My Learning Roadmap 🗺️"):
    st.subheader(f"Your Roadmap: {selected_career}")

    for i, topic in enumerate(
        career_roadmaps[selected_career], start=1
    ):
        st.write(f"**Step {i}:** {topic}")
