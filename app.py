import re
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PDF reporting dependencies
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
)

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="CareerCompass AI | Career Discovery",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# PREMIUM LIGHT THEME
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #F5F8FC;
        color: #172B4D;
    }
    [data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.92);
    }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E5EAF2;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #52627A;
    }
    .brand-card {
        background: linear-gradient(135deg, #102A43 0%, #174A68 100%);
        padding: 24px;
        border-radius: 18px;
        color: white;
        margin-bottom: 18px;
    }
    .brand-card h1 {
        color: white;
        font-size: 27px;
        margin: 0 0 6px 0;
        letter-spacing: -0.7px;
    }
    .brand-card p {
        color: #D7E8F2;
        margin: 0;
        font-size: 14px;
    }
    .eyebrow {
        color: #0D9488;
        font-size: 12px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 7px;
    }
    .section-title {
        color: #102A43;
        font-size: 25px;
        font-weight: 800;
        letter-spacing: -0.6px;
        margin-bottom: 4px;
    }
    .muted {
        color: #64748B;
        font-size: 14px;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 15px;
        padding: 17px 18px;
        min-height: 105px;
    }
    .metric-label {
        color: #64748B;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .7px;
    }
    .metric-value {
        color: #102A43;
        font-size: 27px;
        font-weight: 800;
        margin-top: 5px;
    }
    .career-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 16px;
        padding: 19px;
        margin: 8px 0 13px 0;
    }
    .career-card h3 {
        color: #102A43;
        margin: 0 0 8px 0;
        font-size: 19px;
    }
    .tag {
        display: inline-block;
        background: #E7F6F4;
        color: #087F75;
        border-radius: 20px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 700;
        margin: 2px 4px 2px 0;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        background: #0F766E;
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        padding: 9px 17px;
        min-height: 42px;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: #115E59;
        color: white;
        border: 0;
    }
    div[data-testid="stDownloadButton"] button {
        background: #102A43;
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        min-height: 42px;
    }
    div[data-testid="stDownloadButton"] button:hover {
        background: #174A68;
        color: white;
    }
    .small-note {
        color: #718096;
        font-size: 12px;
    }
    hr {
        border-color: #E5EAF2;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# DATA AND CAREER ENGINE
# ---------------------------------------------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("career_database.csv")
    required = {"career", "interests", "skills", "description", "learning"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "career_database.csv is missing these columns: "
            + ", ".join(sorted(missing))
        )
    for column in required:
        data[column] = data[column].fillna("").astype(str)
    data["combined_text"] = (
        data["interests"] + " " + data["skills"] + " " + data["description"]
    )
    return data


try:
    careers = load_data()
except Exception as exc:
    st.error(f"Unable to load career_database.csv: {exc}")
    st.info("Keep career_database.csv in the same GitHub repository as app.py.")
    st.stop()


@st.cache_resource
def build_recommender(texts):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


vectorizer, career_vectors = build_recommender(tuple(careers["combined_text"]))


def recommend_careers(interests, skills, limit=3):
    profile = f"{interests} {skills}".strip()
    student_vector = vectorizer.transform([profile])
    scores = cosine_similarity(student_vector, career_vectors).flatten()
    top_indices = scores.argsort()[::-1][:limit]
    results = careers.iloc[top_indices].copy()
    results["match_score"] = scores[top_indices] * 100
    return results.reset_index(drop=True)


def words_from_text(text):
    return set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", str(text).lower()))


def skill_gap_for_career(current_skills, career_row):
    current = words_from_text(current_skills)
    learning_text = str(career_row.get("learning", ""))
    recommended_terms = [
        item.strip()
        for item in re.split(r"[,;\n|]", learning_text)
        if item.strip()
    ]

    # Keep meaningful learning phrases and compare their key terms.
    missing = []
    for item in recommended_terms:
        terms = words_from_text(item)
        meaningful = {term for term in terms if len(term) > 2}
        if meaningful and not meaningful.intersection(current):
            missing.append(item)

    return missing[:8]


# ---------------------------------------------------------------------
# ROADMAPS
# ---------------------------------------------------------------------
career_roadmaps = {
    "AI/ML Engineer": [
        "Learn Python programming and write small programs.",
        "Study algebra, probability, statistics and basic calculus.",
        "Practice NumPy, Pandas and data visualization.",
        "Learn supervised and unsupervised machine learning.",
        "Build and document a beginner machine-learning project.",
    ],
    "Data Scientist": [
        "Learn Python and data-handling fundamentals.",
        "Study statistics, probability and data cleaning.",
        "Learn SQL and practice querying datasets.",
        "Explore visualization with Matplotlib or Power BI.",
        "Complete an end-to-end exploratory data analysis project.",
    ],
    "Web Developer": [
        "Learn HTML and semantic page structure.",
        "Practice CSS, layouts and responsive design.",
        "Learn JavaScript fundamentals and browser interactions.",
        "Explore a frontend framework such as React.",
        "Build and publish a responsive website.",
    ],
    "Cybersecurity Analyst": [
        "Understand operating systems and computer networks.",
        "Learn Linux commands and security fundamentals.",
        "Study authentication, access control and safe practices.",
        "Practice in legal beginner cybersecurity labs.",
        "Document a defensive security learning project.",
    ],
    "Cloud Engineer": [
        "Learn Linux and command-line fundamentals.",
        "Understand networking, DNS and web protocols.",
        "Study cloud concepts, regions and core services.",
        "Explore AWS or Azure beginner learning materials.",
        "Deploy a small, low-cost practice application safely.",
    ],
    "UI/UX Designer": [
        "Study layout, typography, color and accessibility basics.",
        "Learn user research and user-centered design.",
        "Practice wireframes and prototypes in Figma.",
        "Test a design with a few users and record feedback.",
        "Create a case study explaining design decisions.",
    ],
    "Software Developer": [
        "Strengthen one programming language such as C or Python.",
        "Learn data structures and algorithm fundamentals.",
        "Practice debugging, testing and version control with Git.",
        "Study object-oriented programming and software design.",
        "Build and document a useful software project.",
    ],
    "Robotics Engineer": [
        "Learn Python and basic programming concepts.",
        "Study physics, electronics and circuit fundamentals.",
        "Understand sensors, actuators and control systems.",
        "Explore robotics simulations and introductory ROS concepts.",
        "Build a small simulation-based robotics project.",
    ],
}

# ---------------------------------------------------------------------
# CHATBOT KNOWLEDGE BASE
# ---------------------------------------------------------------------
career_faq = {
    "ai": "AI/ML engineers develop systems that learn patterns from data. Start with Python, mathematics, data handling and machine learning fundamentals.",
    "machine learning": "Machine learning is a branch of AI in which systems learn patterns from examples. Begin with Python, statistics and small supervised-learning projects.",
    "data science": "Data scientists use statistics, programming and domain knowledge to understand data. Useful foundations include Python, SQL, statistics and visualization.",
    "data analyst": "Data analysts explore data and communicate findings. Start with spreadsheets, SQL, statistics and a visualization tool.",
    "web development": "Web developers build websites and web applications. Start with HTML, CSS and JavaScript, then build responsive projects.",
    "cybersecurity": "Cybersecurity focuses on protecting systems and information. Learn networking, operating systems, security fundamentals and defensive practices.",
    "cloud": "Cloud engineers work with hosted computing infrastructure. Learn Linux, networking, cloud concepts and one provider's fundamentals.",
    "ui ux": "UI/UX designers make digital products easier to use. Learn design principles, user research, wireframing and prototyping.",
    "software": "Software developers design, build and maintain applications. Learn a programming language, data structures, debugging, testing and Git.",
    "robotics": "Robotics combines software, electronics and mechanical systems. Start with Python, basic electronics, sensors and simulation.",
    "computer vision": "Computer vision systems interpret images and video. Learn Python, image processing, linear algebra and introductory deep learning.",
    "nlp": "Natural Language Processing helps computers work with human language. Learn Python, text preprocessing, statistics and language-model basics.",
    "devops": "DevOps connects software development with reliable delivery and operations. Learn Linux, Git, scripting, CI/CD and cloud fundamentals.",
}


def chatbot_answer(question):
    q = question.lower()
    # More specific phrases first to reduce accidental matches.
    ordered_keywords = sorted(career_faq.keys(), key=len, reverse=True)
    for keyword in ordered_keywords:
        if keyword in q:
            return career_faq[keyword]
    return (
        "I can help with AI/ML, Data Science, Data Analytics, Web Development, "
        "Cybersecurity, Cloud, UI/UX, Software Development, Robotics, "
        "Computer Vision, NLP and DevOps. Try asking about one of these areas."
    )


# ---------------------------------------------------------------------
# PDF REPORT
# ---------------------------------------------------------------------
def create_pdf_report(student_name, interests, skills, recommendations):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.62 * inch,
        leftMargin=0.62 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.62 * inch,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#102A43"),
        alignment=TA_CENTER,
        spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="ReportSub",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#64748B"),
        alignment=TA_CENTER,
        spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="CareerHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0F766E"),
        spaceBefore=10,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodySmall",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#334155"),
    ))

    story = [
        Paragraph("CareerCompass AI", styles["ReportTitle"]),
        Paragraph("Personalized Career Discovery Report", styles["ReportSub"]),
    ]

    profile_rows = [
        ["Student", student_name.strip() or "Not provided"],
        ["Interests", interests.strip()],
        ["Current skills", skills.strip()],
    ]
    profile_table = Table(profile_rows, colWidths=[1.25 * inch, 5.45 * inch])
    profile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E7F6F4")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#102A43")),
        ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#334155")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("LEADING", (0, 0), (-1, -1), 13),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EE")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([profile_table, Spacer(1, 18)])
    story.append(Paragraph("Top Career Recommendations", styles["Heading1"]))

    for position, (_, row) in enumerate(recommendations.iterrows(), start=1):
        block = [
            Paragraph(
                f"{position}. {escape(str(row['career']))}",
                styles["CareerHeading"],
            ),
            Paragraph(escape(str(row["description"])), styles["BodySmall"]),
            Spacer(1, 5),
            Paragraph(
                f"<b>Skills and learning areas:</b> {escape(str(row['learning']))}",
                styles["BodySmall"],
            ),
            Spacer(1, 4),
            Paragraph(
                f"<b>Text similarity score:</b> {float(row['match_score']):.1f}%",
                styles["BodySmall"],
            ),
        ]
        gap_items = skill_gap_for_career(skills, row)
        if gap_items:
            block.extend([
                Spacer(1, 4),
                Paragraph(
                    "<b>Suggested areas to explore:</b> "
                    + escape(", ".join(gap_items)),
                    styles["BodySmall"],
                ),
            ])
        block.append(Spacer(1, 10))
        story.append(KeepTogether(block))

    story.extend([
        Spacer(1, 12),
        Paragraph("How to interpret this report", styles["Heading2"]),
        Paragraph(
            "Recommendations are generated using TF-IDF text similarity between "
            "the profile entered and the career descriptions in the dataset. "
            "The score is not a probability, validated aptitude score, or "
            "guarantee of career suitability. Use these suggestions as a starting "
            "point for research, projects and conversations with educators.",
            styles["BodySmall"],
        ),
        Spacer(1, 14),
        Paragraph(
            "Generated by CareerCompass AI",
            ParagraphStyle(
                "FooterNote", parent=styles["BodySmall"],
                alignment=TA_CENTER, textColor=colors.HexColor("#64748B")
            ),
        ),
    ])

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 2px 18px 2px;">
            <div style="font-size: 34px;">🎓</div>
            <div style="font-size: 21px; font-weight: 800; color: #102A43;">
                CareerCompass
            </div>
            <div style="font-size: 11px; color: #0F766E; font-weight: 800;
                        letter-spacing: 1.2px;">AI CAREER DISCOVERY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Career Explorer",
            "Career Assistant",
            "Learning Roadmaps",
            "About",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("A student-focused career discovery companion.")
    st.caption(f"Career library · {len(careers)} paths")


# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="brand-card">
            <div class="eyebrow" style="color:#78D5CA;">YOUR NEXT STEP STARTS HERE</div>
            <h1>Find a direction. Build your future.</h1>
            <p>Explore career paths that connect your interests, current skills and learning goals.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3 = st.columns(3)
    with metric1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Career paths</div>'
            f'<div class="metric-value">{len(careers)}</div></div>',
            unsafe_allow_html=True,
        )
    with metric2:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Learning roadmaps</div>'
            '<div class="metric-value">8</div></div>',
            unsafe_allow_html=True,
        )
    with metric3:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Career tools</div>'
            '<div class="metric-value">3+</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="section-title">Build your student profile</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Share a little about what interests you and what you know today.</div>',
        unsafe_allow_html=True,
    )

    with st.form("career_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input(
                "Your name",
                value=st.session_state.get("student_name", ""),
                placeholder="Enter your name",
            )
            interests = st.text_area(
                "Your interests",
                value=st.session_state.get("student_interests", ""),
                placeholder="Example: AI, coding, mathematics, design, problem-solving...",
                height=130,
            )
        with col2:
            skills = st.text_area(
                "Your current skills",
                value=st.session_state.get("student_skills", ""),
                placeholder="Example: Python basics, C programming, teamwork...",
                height=130,
            )
            st.markdown(
                '<div class="small-note">You can include beginner skills too. '
                'There is no need to know everything already.</div>',
                unsafe_allow_html=True,
            )
        submitted = st.form_submit_button(
            "✨ Generate my career recommendations",
            use_container_width=True,
        )

    if submitted:
        if not interests.strip() or not skills.strip():
            st.warning("Please enter both your interests and current skills.")
        else:
            st.session_state.student_name = name
            st.session_state.student_interests = interests
            st.session_state.student_skills = skills
            st.session_state.recommendations = recommend_careers(
                interests, skills, limit=3
            )
            st.success("Your career recommendations are ready.")

    if "recommendations" in st.session_state:
        recommendations = st.session_state.recommendations
        student_name = st.session_state.get("student_name", "")
        student_interests = st.session_state.get("student_interests", "")
        student_skills = st.session_state.get("student_skills", "")

        st.divider()
        st.markdown('<div class="section-title">Your recommended career paths</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="muted">These suggestions are ranked by text similarity '
            'to the profile you entered.</div>',
            unsafe_allow_html=True,
        )

        for position, (_, career) in enumerate(recommendations.iterrows(), start=1):
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"### {position}. {career['career']}")
                    st.write(career["description"])
                with right:
                    st.metric("Text similarity", f"{career['match_score']:.1f}%")
                st.markdown("**Learning areas**")
                st.write(career["learning"])

                gaps = skill_gap_for_career(student_skills, career)
                if gaps:
                    st.markdown("**Suggested areas to explore**")
                    st.write(", ".join(gaps))
                else:
                    st.caption("Add more detail to your profile to explore possible learning gaps.")

        pdf_bytes = create_pdf_report(
            student_name,
            student_interests,
            student_skills,
            recommendations,
        )
        st.download_button(
            "📄 Download professional career report",
            data=pdf_bytes,
            file_name="CareerCompass_Professional_Career_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        st.info(
            "Important: Text similarity is not a probability, aptitude test, "
            "or guarantee of career fit. Explore the careers and decide what "
            "matches your goals."
        )


# ---------------------------------------------------------------------
# CAREER EXPLORER
# ---------------------------------------------------------------------
elif page == "Career Explorer":
    st.markdown('<div class="eyebrow">EXPLORE POSSIBILITIES</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Career Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Browse the career library and discover what different roles involve.</div>',
        unsafe_allow_html=True,
    )

    search = st.text_input("Search careers", placeholder="Try AI, design, data, cloud...")
    category_options = ["All careers", "Technology", "Data & AI", "Design", "Infrastructure"]
    category = st.selectbox("Career area", category_options)

    category_map = {
        "Data & AI": [
            "AI/ML Engineer", "Data Scientist", "Data Analyst", "Data Engineer",
            "NLP Engineer", "Computer Vision Engineer", "Research Scientist",
            "Bioinformatics Specialist",
        ],
        "Design": ["UI/UX Designer", "Web Developer", "Game Developer", "AR/VR Developer"],
        "Infrastructure": [
            "Cloud Engineer", "DevOps Engineer", "Cybersecurity Analyst",
            "Database Administrator", "Network Engineer", "IT Support Specialist",
        ],
    }

    filtered = careers.copy()
    if search.strip():
        searchable = (
            filtered["career"] + " " + filtered["description"] + " "
            + filtered["interests"] + " " + filtered["skills"]
        ).str.lower()
        filtered = filtered[searchable.str.contains(re.escape(search.lower()), na=False)]

    if category in category_map:
        filtered = filtered[filtered["career"].isin(category_map[category])]

    st.caption(f"Showing {len(filtered)} career path(s)")
    if filtered.empty:
        st.warning("No careers match that search. Try a broader keyword.")
    else:
        for _, career in filtered.iterrows():
            with st.container(border=True):
                st.markdown(f"### {career['career']}")
                st.write(career["description"])
                a, b = st.columns(2)
                with a:
                    st.markdown("**Related interests and skills**")
                    st.write(career["interests"])
                    st.write(career["skills"])
                with b:
                    st.markdown("**Learning areas**")
                    st.write(career["learning"])


# ---------------------------------------------------------------------
# CAREER ASSISTANT
# ---------------------------------------------------------------------
elif page == "Career Assistant":
    st.markdown('<div class="eyebrow">CAREER QUESTIONS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Career Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Ask a question about a career path, required skills or where to begin.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("#### 🤖 Ask CareerCompass")
        question = st.text_input(
            "Your question",
            placeholder="Example: What should I learn for AI/ML?",
            key="assistant_question",
        )
        if st.button("Get guidance", use_container_width=True):
            if question.strip():
                st.session_state.assistant_answer = chatbot_answer(question)
            else:
                st.warning("Enter a question first.")

        if "assistant_answer" in st.session_state:
            st.success(st.session_state.assistant_answer)

    st.markdown("**Try asking about:**")
    examples = [
        "What does an AI/ML engineer do?",
        "How do I start web development?",
        "What skills does a data analyst need?",
        "What is computer vision?",
        "How can I begin learning cybersecurity?",
    ]
    for example in examples:
        st.markdown(f"- {example}")

    st.caption(
        "The current assistant uses a curated keyword-based FAQ. "
        "It is not a generative AI chatbot and may not understand every wording."
    )


# ---------------------------------------------------------------------
# LEARNING ROADMAPS
# ---------------------------------------------------------------------
elif page == "Learning Roadmaps":
    st.markdown('<div class="eyebrow">LEARN STEP BY STEP</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Learning Roadmaps</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Choose a path to see a beginner-friendly sequence of learning steps.</div>',
        unsafe_allow_html=True,
    )

    selected_career = st.selectbox(
        "Choose a career path",
        list(career_roadmaps.keys()),
    )
    if st.button("Show learning roadmap", use_container_width=True):
        st.session_state.selected_roadmap = selected_career

    roadmap_to_show = st.session_state.get("selected_roadmap", selected_career)
    if roadmap_to_show in career_roadmaps:
        st.markdown(f"### {roadmap_to_show}")
        st.progress(0.0, text="Your learning journey starts here")
        for number, topic in enumerate(career_roadmaps[roadmap_to_show], start=1):
            with st.container(border=True):
                col_num, col_text = st.columns([1, 8])
                with col_num:
                    st.markdown(
                        f"<div style='background:#E7F6F4;color:#087F75;"
                        f"border-radius:50%;width:38px;height:38px;"
                        f"display:flex;align-items:center;justify-content:center;"
                        f"font-weight:800;'>{number}</div>",
                        unsafe_allow_html=True,
                    )
                with col_text:
                    st.markdown(f"**Step {number}**")
                    st.write(topic)


# ---------------------------------------------------------------------
# ABOUT
# ---------------------------------------------------------------------
elif page == "About":
    st.markdown('<div class="eyebrow">ABOUT THE PROJECT</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">About CareerCompass AI</div>', unsafe_allow_html=True)
    st.write(
        "CareerCompass AI is a student-focused career discovery application. "
        "It uses a career information dataset and content-based text similarity "
        "to suggest career paths based on interests and current skills."
    )

    st.markdown("### How the recommendation engine works")
    st.markdown(
        """
        1. The student enters interests and current skills.
        2. The app converts the profile and career descriptions into TF-IDF vectors.
        3. Cosine similarity compares the profile with the career dataset.
        4. The app displays the three highest-scoring career descriptions.
        """
    )

    st.markdown("### Technology stack")
    tech1, tech2, tech3 = st.columns(3)
    with tech1:
        st.markdown("**Python**")
        st.caption("Application logic")
    with tech2:
        st.markdown("**Scikit-learn**")
        st.caption("TF-IDF and cosine similarity")
    with tech3:
        st.markdown("**Streamlit**")
        st.caption("Interactive web interface")

    st.markdown("### Current capabilities")
    st.markdown(
        """
        - Career recommendations from the supplied career dataset
        - Searchable career explorer
        - Keyword-based career FAQ assistant
        - Beginner learning roadmaps for eight careers
        - Downloadable PDF career report
        - Exploratory skill-gap suggestions
        """
    )

    st.warning(
        "CareerCompass AI is an educational exploration tool. It does not "
        "replace professional career counselling, aptitude assessment or "
        "advice from teachers and mentors."
    )


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.divider()
footer_left, footer_right = st.columns([3, 1])
with footer_left:
    st.caption("© CareerCompass AI · Career discovery, made clearer.")
with footer_right:
    st.caption("Built with Python + Streamlit")
