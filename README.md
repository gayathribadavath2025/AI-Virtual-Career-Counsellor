# 🎯 CareerCompass AI
### Explore. Learn. Grow.

CareerCompass AI is a web-based career exploration platform designed to help students discover potential career paths based on their interests and skills.

## 🌟 Features

- **Career Recommendations:** Recommends relevant careers using TF-IDF and cosine similarity.
- **Career Explorer:** Explore 28 different career options.
- **Career Assistant:** Get answers to frequently asked career-related questions.
- **Learning Roadmaps:** Follow structured learning paths for 8 career domains.
- **PDF Reports:** Download personalized career recommendation reports.
- **Premium Light UI:** Clean, modern and responsive interface.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity
- ReportLab

## 🧠 How It Works

1. Students enter their interests and current skills.
2. The application processes the profile using TF-IDF vectorization.
3. Cosine similarity compares the profile with career descriptions.
4. The platform displays the top matching career options.
5. Students can explore career information and download a PDF report.

**Note:** Match scores represent text similarity, not probabilities or validated career aptitude assessments. The Career Assistant uses keyword-based FAQ matching.

## 🚀 Live Application

[Open CareerCompass AI](https://ai-virtual-career-counsellor-44xutmzxzwkp4dtduzbbqu.streamlit.app/)

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/gayathribadavath2025/AI-Virtual-Career-Counsellor.git
```

Navigate to the project folder:

```bash
cd AI-Virtual-Career-Counsellor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
AI-Virtual-Career-Counsellor/
│
├── app.py
├── career_database.csv
├── requirements.txt
└── README.md
```

## 🎓 Project Objective

The objective of CareerCompass AI is to provide students with an accessible platform to explore career opportunities, understand required skills and plan their learning journeys.

## 👩‍💻 Developer

**Developed as an AI/ML internship project.**

---

*CareerCompass AI — Explore. Learn. Grow.*
