import streamlit as st
import pandas as pd
import re
from io import BytesIO
from html import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CareerCompass AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# PREMIUM LIGHT DESIGN
# ==========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F8FC;
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E6ECF3;
}

[data-testid="stSidebar"] * {
    color: #172B4D;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #142D4E;
    letter-spacing: -1px;
}

.subtitle {
    font-size: 15px;
    color: #718096;
    margin-top: -10px;
    margin-bottom: 28px;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #142D4E;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: white;
    padding: 23px;
    border-radius: 15px;
    border: 1px solid #E5EBF2;
    box-shadow: 0 3px 12px rgba(20,45,78,0.04);
}

.metric-label {
    font-size: 13px;
    color: #718096;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    color: #142D4E;
    font-weight: 800;
    margin-top: 8px;
}

.career-card {
    background: white;
    border: 1px solid #E3EAF2;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 15px;
}

.career-card h3 {
    color: #142D4E;
    font-size: 19px;
}

.career-card p {
    color: #64748B;
    line-height: 1.6;
}

.tag {
    display: inline-block;
    background: #E7F7F5;
    color: #087E75;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
}

.hero {
    background: linear-gradient(120deg, #142D4E, #176B75);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
}

.hero p {
    color: #DCEBF2;
    font-size: 15px;
}

.stButton > button {
    background: #087E75;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #06665F;
    color: white;
    border: none;
}

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 9px;
}

hr {
    border-color: #E5EBF2;
}
/* Text and input visibility fixes */

.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp div {
    color: #24364B;
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #8492A6 !important;
    -webkit-text-fill-color: #8492A6 !important;
    opacity: 1 !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border: 1px solid #087E75 !important;
    box-shadow: 0 0 0 2px rgba(8,126,117,0.12) !important;
}

[data-testid="stAppViewContainer"] {
    background-color: #F5F8FC;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD CAREER DATABASE
# ==========================================================

@st.cache_data
def load_data():

    df = pd.read_csv("career_database.csv")

    df.columns = [
        str(col).strip().lower() for col in df.columns
    ]

    if "career" not in df.columns:
        raise ValueError(
            "career_database.csv must contain a 'career' column."
        )

    for col in [
        "description", "learning",
        "interests", "skills", "category"
    ]:
        if col not in df.columns:
            df[col] = ""

    df = df.fillna("")

    return df


try:
    career_df = load_data()

except Exception as e:
    st.error(f"Unable to load career database: {e}")
    st.stop()


# ==========================================================
# RECOMMENDATION ENGINE
# ==========================================================

@st.cache_resource
def build_recommender(data):

    combined = (
        data["career"].astype(str) + " " +
        data["description"].astype(str) + " " +
        data["learning"].astype(str) + " " +
        data["interests"].astype(str) + " " +
        data["skills"].astype(str)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(combined)

    return vectorizer, matrix


vectorizer, career_matrix = build_recommender(career_df)


def recommend_careers(interests, skills):

    profile = f"{interests} {skills}"

    if not profile.strip():
        return pd.DataFrame()

    profile_vector = vectorizer.transform([profile])

    scores = cosine_similarity(
        profile_vector,
        career_matrix
    ).flatten()

    results = career_df.copy()

    results["match_score"] = scores * 100

    results = results.sort_values(
        by="match_score",
        ascending=False
    )

    return results.head(5)


# ==========================================================
# LEARNING ROADMAPS
# ==========================================================

roadmaps = {

    "AI/ML Engineer": [
        "Learn Python programming",
        "Study mathematics and statistics",
        "Understand NumPy and Pandas",
        "Learn Machine Learning fundamentals",
        "Practice Scikit-learn",
        "Explore Deep Learning",
        "Build AI/ML projects",
        "Create a professional portfolio"
    ],

    "Data Scientist": [
        "Learn Python",
        "Study statistics and probability",
        "Learn SQL",
        "Practice Pandas and NumPy",
        "Learn data visualization",
        "Study Machine Learning",
        "Build data science projects",
        "Create a portfolio"
    ],

    "Web Developer": [
        "Learn HTML",
        "Learn CSS",
        "Study JavaScript",
        "Understand responsive design",
        "Learn frontend frameworks",
        "Learn backend development",
        "Understand databases",
        "Build and deploy websites"
    ],

    "Cybersecurity Analyst": [
        "Understand computer networks",
        "Learn Linux fundamentals",
        "Study operating systems",
        "Learn security fundamentals",
        "Understand cryptography",
        "Study ethical security practices",
        "Practice in legal training labs",
        "Build security knowledge projects"
    ],

    "Cloud Engineer": [
        "Learn networking fundamentals",
        "Understand Linux",
        "Study cloud computing concepts",
        "Learn AWS, Azure or Google Cloud",
        "Understand storage and databases",
        "Study cloud security",
        "Practice cloud deployment",
        "Build cloud projects"
    ],

    "Software Developer": [
        "Learn C or Python",
        "Study data structures",
        "Learn algorithms",
        "Understand object-oriented programming",
        "Learn Git and GitHub",
        "Study databases",
        "Build applications",
        "Practice software development"
    ],

    "UI/UX Designer": [
        "Understand design principles",
        "Study typography and colours",
        "Learn user research",
        "Understand wireframing",
        "Practice Figma",
        "Study user experience",
        "Create prototypes",
        "Build a design portfolio"
    ],

    "Robotics Engineer": [
        "Learn C and Python",
        "Study mathematics",
        "Understand electronics",
        "Learn sensors and actuators",
        "Study robotics fundamentals",
        "Explore Arduino and simulation",
        "Learn control systems",
        "Build robotics projects"
    ]

}


# ==========================================================
# CAREER ASSISTANT
# ==========================================================

faq_data = {

    "machine learning": (
        "Machine Learning allows computers to learn patterns "
        "from data and make predictions. Start with Python, "
        "statistics and Scikit-learn."
    ),

    "artificial intelligence": (
        "Artificial Intelligence focuses on building systems "
        "that perform tasks requiring intelligent behaviour. "
        "Start with Python, mathematics and AI fundamentals."
    ),

    "data science": (
        "Data Science combines statistics, programming and "
        "data analysis to extract useful insights."
    ),

    "web development": (
        "Web development involves creating websites and web "
        "applications using HTML, CSS, JavaScript and backend tools."
    ),

    "cybersecurity": (
        "Cybersecurity focuses on protecting systems, networks "
        "and information. Learn networking, Linux and security fundamentals."
    ),

    "cloud computing": (
        "Cloud computing provides computing services over the "
        "internet. Explore AWS, Azure or Google Cloud."
    ),

    "python": (
        "Python is a beginner-friendly programming language "
        "widely used in AI, data science and software development."
    ),

    "skills": (
        "Important career skills include communication, "
        "problem-solving, programming, teamwork and continuous learning."
    ),

    "internship": (
        "Build projects, maintain GitHub repositories, prepare "
        "your resume and apply through official internship portals."
    ),

    "resume": (
        "A good resume should include education, technical skills, "
        "projects, certifications and relevant experience."
    ),

    "roadmap": (
        "Choose a career, learn its fundamentals, practise "
        "regularly, build projects and create a portfolio."
    )
}


def career_assistant(question):

    question = question.lower()

    for keyword, answer in faq_data.items():

        if keyword in question:
            return answer

    return (
        "I can help with questions about AI, Machine Learning, "
        "Data Science, Python, Web Development, Cybersecurity, "
        "Cloud Computing, internships, skills and resumes. "
        "Try asking about one of these topics."
    )


# ==========================================================
# PDF REPORT GENERATOR
# ==========================================================

def generate_pdf(name, interests, skills, recommendations):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#142D4E"),
        alignment=TA_CENTER,
        fontSize=23,
        spaceAfter=18
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#087E75"),
        spaceBefore=14,
        spaceAfter=8
    )

    normal = styles["BodyText"]

    story = []

    story.append(
        Paragraph("CareerCompass AI", title_style)
    )

    story.append(
        Paragraph("Personal Career Guidance Report", styles["Heading2"])
    )

    story.append(Spacer(1, 15))

    story.append(Paragraph("Student Profile", heading_style))

    story.append(Paragraph(
        f"<b>Name:</b> {escape(name)}", normal
    ))

    story.append(Paragraph(
        f"<b>Interests:</b> {escape(interests)}", normal
    ))

    story.append(Paragraph(
        f"<b>Skills:</b> {escape(skills)}", normal
    ))

    story.append(Paragraph(
        "Recommended Careers", heading_style
    ))

    table_data = [
        ["Career", "Match Score"]
    ]

    for _, row in recommendations.iterrows():

        table_data.append([
            str(row["career"]),
            f"{row['match_score']:.2f}%"
        ])

    table = Table(
        table_data,
        colWidths=[300, 130]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#142D4E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5,
         colors.HexColor("#DCE5ED")),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.append(table)

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Important Note", heading_style
    ))

    story.append(Paragraph(
        "Match scores are based on TF-IDF text similarity "
        "between the supplied profile and career descriptions. "
        "They are not probabilities, validated aptitude scores "
        "or guarantees of career suitability. Use these results "
        "as exploratory guidance.",
        normal
    ))

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    st.markdown("## 🎯 CareerCompass AI")

    st.caption("Your Career Discovery Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Career Explorer",
            "Career Assistant",
            "Learning Roadmaps",
            "About"
        ]
    )

    st.divider()

    st.caption("Explore. Learn. Grow.")

    st.caption("CareerCompass AI © 2026")


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Discover Your Career Potential</h1>
        <p>
        Explore career opportunities, discover relevant skills
        and create your learning journey with CareerCompass AI.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">CAREERS AVAILABLE</div>
            <div class="metric-value">{len(career_df)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">LEARNING ROADMAPS</div>
            <div class="metric-value">8</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">CAREER ASSISTANT</div>
            <div class="metric-value">24/7</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Build Your Student Profile</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter your details to explore careers that match "
        "your interests and skills."
    )

    with st.form("student_profile"):

        name = st.text_input(
            "Full Name",
            placeholder="Enter your name"
        )

        interests = st.text_area(
            "Your Interests",
            placeholder="Example: Artificial Intelligence, coding, data analysis"
        )

        skills = st.text_area(
            "Your Current Skills",
            placeholder="Example: Python, C programming, communication"
        )

        submitted = st.form_submit_button(
            "Discover My Career Path",
            use_container_width=True
        )

    if submitted:

        if not name.strip():
            st.warning("Please enter your name.")

        elif not interests.strip() and not skills.strip():
            st.warning(
                "Please enter at least one interest or skill."
            )

        else:

            recommendations = recommend_careers(
                interests, skills
            )

            st.session_state["recommendations"] = recommendations
            st.session_state["student_name"] = name
            st.session_state["student_interests"] = interests
            st.session_state["student_skills"] = skills

            st.success(
                "Your career recommendations are ready!"
            )

    if "recommendations" in st.session_state:

        recommendations = st.session_state["recommendations"]

        st.markdown(
            '<div class="section-title">Your Career Recommendations</div>',
            unsafe_allow_html=True
        )

        for _, row in recommendations.iterrows():

            st.markdown(f"""
            <div class="career-card">
                <h3>{escape(str(row['career']))}</h3>
                <p>{escape(str(row['description']))}</p>
                <span class="tag">
                    Similarity Score: {row['match_score']:.2f}%
                </span>
                <br><br>
                <b>Suggested Learning:</b>
                <p>{escape(str(row['learning']))}</p>
            </div>
            """, unsafe_allow_html=True)

        pdf = generate_pdf(
            st.session_state["student_name"],
            st.session_state["student_interests"],
            st.session_state["student_skills"],
            recommendations
        )

        st.download_button(
            "📄 Download Career Report",
            data=pdf,
            file_name="CareerCompass_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# ==========================================================
# CAREER EXPLORER
# ==========================================================

elif page == "Career Explorer":

    st.markdown(
        '<div class="main-title">Career Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore career paths, required skills and opportunities.'
        '</div>',
        unsafe_allow_html=True
    )

    search = st.text_input(
        "Search careers",
        placeholder="Search by career name or keyword..."
    )

    categories = ["All"]

    if "category" in career_df.columns:

        categories += sorted([
            str(x) for x in career_df["category"].unique()
            if str(x).strip()
        ])

    selected_category = st.selectbox(
        "Filter by category",
        categories
    )

    filtered = career_df.copy()

    if search:

        searchable = (
            filtered["career"].astype(str) + " " +
            filtered["description"].astype(str) + " " +
            filtered["learning"].astype(str)
        )

        filtered = filtered[
            searchable.str.contains(
                re.escape(search),
                case=False,
                na=False
            )
        ]

    if (
        selected_category != "All"
        and "category" in filtered.columns
    ):

        filtered = filtered[
            filtered["category"] == selected_category
        ]

    st.caption(
        f"Showing {len(filtered)} career options"
    )

    for _, row in filtered.iterrows():

        with st.container(border=True):

            st.subheader(str(row["career"]))

            st.write(str(row["description"]))

            st.markdown("**Skills to explore:**")

            st.write(str(row["learning"]))


# ==========================================================
# CAREER ASSISTANT
# ==========================================================

elif page == "Career Assistant":

    st.markdown(
        '<div class="main-title">Career Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Get quick answers to common career and learning questions.'
        '</div>',
        unsafe_allow_html=True
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask a career-related question..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        answer = career_assistant(question)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    if st.button("Clear Conversation"):

        st.session_state.chat_history = []
        st.rerun()

    with st.expander("Example questions"):

        st.write("- What is Machine Learning?")
        st.write("- How do I start Data Science?")
        st.write("- What skills are needed for Python?")
        st.write("- How can I prepare for internships?")
        st.write("- How do I create a good resume?")


# ==========================================================
# LEARNING ROADMAPS
# ==========================================================

elif page == "Learning Roadmaps":

    st.markdown(
        '<div class="main-title">Learning Roadmaps</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Follow structured beginner-friendly learning paths.'
        '</div>',
        unsafe_allow_html=True
    )

    career = st.selectbox(
        "Choose your career",
        list(roadmaps.keys())
    )

    st.markdown(
        f'<div class="section-title">{escape(career)} Roadmap</div>',
        unsafe_allow_html=True
    )

    for i, step in enumerate(roadmaps[career], 1):

        with st.container(border=True):

            st.markdown(f"### Step {i}")

            st.write(step)

    st.info(
        "Learning timelines depend on your experience, "
        "practice and available study time."
    )


# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "About":

    st.markdown(
        '<div class="main-title">About CareerCompass AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'A student-focused career exploration platform.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    ### 🎯 Our Mission

    CareerCompass AI helps students explore career options,
    understand learning requirements and discover possible
    career directions based on their interests and skills.

    ### ✨ Platform Features

    - Career recommendations
    - Career exploration
    - Career FAQ assistant
    - Learning roadmaps
    - Downloadable career reports

    ### 🧠 Technology Stack

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - TF-IDF
    - Cosine Similarity
    - ReportLab

    ### 📌 Recommendation Method

    Career recommendations are generated using TF-IDF
    vectorization and cosine similarity.

    The assistant uses keyword-based FAQ matching.
    It is not a generative AI chatbot.

    ### ⚠️ Disclaimer

    Career recommendations are exploratory suggestions.
    Similarity scores do not represent probabilities,
    validated aptitude results or guaranteed career outcomes.
    """)

    st.divider()

    st.markdown(
        "**CareerCompass AI** — Explore. Learn. Grow."
    )
