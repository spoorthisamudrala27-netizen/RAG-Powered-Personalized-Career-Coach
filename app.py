
import streamlit as st
import pdfplumber
import pandas as pd
import sqlite3
import requests
import re
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ======================================================
# 1. CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="Next-Gen RAG Career Coach",
    page_icon="🎯",
    layout="wide"
)

DB_NAME = "career_history.db"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen3.5:4b"

# ======================================================
# 2. DATABASE
# ======================================================

def initialize_database():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            job_role TEXT,
            match_score REAL,
            analysis_date TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_history(filename, role, score):

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        INSERT INTO history
        (filename, job_role, match_score, analysis_date)
        VALUES (?, ?, ?, ?)
    """, (
        filename,
        role,
        score,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(DB_NAME)

    df = pd.read_sql_query(
        "SELECT * FROM history ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


initialize_database()

# ======================================================
# 3. RESUME EXTRACTION
# ======================================================

def extract_resume(uploaded_file):

    text = ""

    with pdfplumber.open(uploaded_file) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text.strip()


# ======================================================
# 4. SKILL DATABASE
# ======================================================

SKILL_DATABASE = [
    "python",
    "java",
    "c",
    "c++",
    "javascript",
    "typescript",
    "html",
    "css",
    "react",
    "next.js",
    "node.js",
    "sql",
    "mysql",
    "mongodb",
    "postgresql",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "data science",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "streamlit",
    "flask",
    "django",
    "fastapi",
    "git",
    "github",
    "docker",
    "aws",
    "azure",
    "linux",
    "power bi",
    "tableau",
    "excel",
    "communication",
    "problem solving",
    "leadership",
    "teamwork",
    "cloud computing",
    "rest api",
    "spring boot",
    "data structures",
    "algorithms",
    "figma",
    "cybersecurity",
    "networking"
]


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in SKILL_DATABASE:

        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))


# ======================================================
# 5. RESUME AND JOB MATCHING
# ======================================================

def calculate_match(resume_text, job_description):

    if not resume_text.strip() or not job_description.strip():
        return 0, [], []

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform([
            resume_text,
            job_description
        ])

        similarity = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]

        score = round(float(similarity) * 100, 2)

    except ValueError:

        score = 0

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    matched = [
        skill for skill in job_skills
        if skill in resume_skills
    ]

    missing = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    return score, matched, missing


# ======================================================
# 6. RESUME QUALITY CHECKER
# ======================================================

def check_resume_quality(text):

    checks = {

        "Email address": bool(
            re.search(
                r"[\w.+-]+@[\w.-]+\.\w+",
                text
            )
        ),

        "Phone number": bool(
            re.search(r"\b\d{10}\b", text)
        ),

        "Education section": bool(
            re.search(
                r"education|qualification|academic",
                text,
                re.I
            )
        ),

        "Skills section": bool(
            re.search(
                r"skills|technical skills",
                text,
                re.I
            )
        ),

        "Projects section": bool(
            re.search(
                r"projects|project experience",
                text,
                re.I
            )
        ),

        "Experience section": bool(
            re.search(
                r"experience|internship",
                text,
                re.I
            )
        ),

        "Achievements section": bool(
            re.search(
                r"achievement|certification|award",
                text,
                re.I
            )
        ),

        "Summary section": bool(
            re.search(
                r"summary|objective|profile",
                text,
                re.I
            )
        )
    }

    percentage = round(
        sum(checks.values()) / len(checks) * 100,
        2
    )

    return checks, percentage


# ======================================================
# 7. OLLAMA AI CONNECTION
# ======================================================

def ask_ollama(prompt):

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=240
        )

        response.raise_for_status()

        return response.json().get(
            "response",
            "No response generated."
        )

    except requests.exceptions.ConnectionError:

        return (
            "Ollama is not running. Start Ollama "
            "and try again."
        )

    except requests.exceptions.Timeout:

        return (
            "AI request timed out. Try a shorter prompt "
            "or a smaller model."
        )

    except Exception as error:

        return f"AI Error: {str(error)}"


# ======================================================
# 8. AI RESUME IMPROVEMENT
# ======================================================

def improve_resume(resume_text):

    prompt = f"""
You are an expert resume reviewer.

Analyze this resume:

{resume_text[:10000]}

Provide:

1. Resume strengths.
2. Weaknesses.
3. Professional wording improvements.
4. Missing sections.
5. Project description improvements.
6. Achievement improvements.
7. Formatting recommendations.

Do not invent skills, qualifications or experience.
Only suggest changes supported by the resume.
"""

    return ask_ollama(prompt)


# ======================================================
# 9. AI LEARNING ROADMAP
# ======================================================

def generate_roadmap(missing_skills, job_role):

    if not missing_skills:

        return (
            "No missing skills were identified from "
            "the supplied job description."
        )

    prompt = f"""
You are an expert career mentor.

Target job role: {job_role}

Skills to develop:
{', '.join(missing_skills)}

Create a detailed 8-week learning roadmap.

For each week include:

1. Topics to learn.
2. Important concepts.
3. Practical exercises.
4. Mini projects.
5. Learning outcomes.

Also provide:
- Free learning resource suggestions.
- Recommended portfolio projects.
- Interview preparation tips.

Make the roadmap suitable for a beginner.
Do not assume the candidate already knows the missing skills.
"""

    return ask_ollama(prompt)


# ======================================================
# 10. JOB ROLE RECOMMENDATIONS
# ======================================================

JOB_ROLES = {

    "Python Developer": [
        "python", "django", "flask", "sql", "git"
    ],

    "Java Developer": [
        "java", "sql", "spring boot", "git"
    ],

    "Data Analyst": [
        "python", "sql", "excel",
        "power bi", "data analysis", "pandas"
    ],

    "Data Scientist": [
        "python", "machine learning",
        "data science", "pandas", "numpy"
    ],

    "AI/ML Engineer": [
        "python", "machine learning",
        "deep learning", "tensorflow",
        "artificial intelligence"
    ],

    "Frontend Developer": [
        "html", "css", "javascript", "react"
    ],

    "Full Stack Developer": [
        "html", "css", "javascript",
        "react", "node.js", "sql"
    ],

    "Cloud Engineer": [
        "aws", "azure", "linux",
        "docker", "cloud computing"
    ],

    "Cybersecurity Analyst": [
        "cybersecurity", "networking", "linux"
    ]
}


def recommend_roles(resume_text):

    resume_skills = set(
        extract_skills(resume_text)
    )

    recommendations = []

    for role, required_skills in JOB_ROLES.items():

        matched = resume_skills.intersection(
            set(required_skills)
        )

        score = round(
            len(matched) / len(required_skills) * 100,
            2
        )

        recommendations.append({

            "Job Role": role,

            "Skill Coverage": score,

            "Matched Skills": ", ".join(
                sorted(matched)
            )

        })

    recommendations.sort(
        key=lambda x: x["Skill Coverage"],
        reverse=True
    )

    return pd.DataFrame(recommendations)


# ======================================================
# 11. AI INTERVIEWER
# ======================================================

def generate_interview(resume_text, job_role):

    prompt = f"""
You are a professional technical interviewer.

Candidate resume:

{resume_text[:9000]}

Target job role:

{job_role}

Prepare:

1. Five technical questions.
2. Three project-related questions.
3. Three HR questions.
4. Suggested answer points.
5. Follow-up questions.
6. Interview preparation advice.

Keep the questions relevant to the resume.
Do not invent candidate experience.
"""

    return ask_ollama(prompt)


# ======================================================
# 12. AI CAREER CHATBOT
# ======================================================

def career_chat(
    resume_text,
    question,
    job_description=""
):

    prompt = f"""
You are an intelligent AI Career Coach.

Candidate Resume:

{resume_text[:9000]}

Job Description:

{job_description[:4000]}

Candidate Question:

{question}

Answer in a clear, professional and helpful manner.

Provide practical career guidance.
Use the resume as context.
Do not invent information about the candidate.
"""

    return ask_ollama(prompt)


# ======================================================
# 13. PDF REPORT
# ======================================================

def create_pdf_report(
    filename,
    role,
    score,
    matched,
    missing,
    quality
):

    buffer = io.BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    y = height - 60

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawString(
        45,
        y,
        "AI Career Analysis Report"
    )

    y -= 40

    pdf.setFont(
        "Helvetica",
        11
    )

    lines = [

        f"Resume: {filename}",

        f"Target Job Role: {role}",

        f"Job Match Score: {score}%",

        f"Resume Quality Score: {quality}%",

        "",

        "Matched Skills:",

        ", ".join(matched) if matched else "None",

        "",

        "Missing Skills:",

        ", ".join(missing) if missing else "None"

    ]

    for line in lines:

        if y < 60:

            pdf.showPage()

            y = height - 60

            pdf.setFont(
                "Helvetica",
                11
            )

        pdf.drawString(
            45,
            y,
            line[:100]
        )

        y -= 23

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# ======================================================
# 14. SESSION STATE
# ======================================================

defaults = {

    "resume_text": "",

    "filename": "",

    "job_description": "",

    "job_role": "Software Developer",

    "score": 0,

    "matched": [],

    "missing": [],

    "quality": 0,

    "quality_checks": {},

    "chat_history": [],

    "analysis_done": False,

    "interview_result": ""

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ======================================================
# 15. DESIGN
# ======================================================

st.markdown("""
<style>

.main {
    background-color: #f6f7fb;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #25263b;
}

.subtitle {
    font-size: 17px;
    color: #62677a;
}

</style>
""", unsafe_allow_html=True)


# ======================================================
# 16. APPLICATION HEADER
# ======================================================

st.markdown(
    '<div class="main-title">'
    '🎯 Next-Gen RAG Career Coach & AI Interviewer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your Resume or Curriculum PDF to unlock '
    'personalized career trajectories, dynamic upskilling '
    'paths and simulated technical interviews.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ======================================================
# 17. SIDEBAR NAVIGATION
# ======================================================

st.sidebar.title("🎯 Career Workspace")

page = st.sidebar.radio(

    "Navigation",

    [

        "Dashboard",

        "Resume Analysis",

        "Skill Gap & Roadmap",

        "Job Recommendations",

        "Multiple Job Comparison",

        "AI Interviewer",

        "AI Career Chatbot",

        "Analysis History"

    ]

)

st.sidebar.divider()

st.sidebar.info(
    "Upload your resume once in Dashboard. "
    "All features use the same uploaded resume."
)

if st.session_state.resume_text:

    st.sidebar.success(
        f"Resume loaded: {st.session_state.filename}"
    )

else:

    st.sidebar.warning(
        "No resume uploaded yet."
    )


# ======================================================
# 18. DASHBOARD
# ======================================================

if page == "Dashboard":

    st.header("📄 Upload Your Resume")

    uploaded_file = st.file_uploader(
        "Upload your Resume PDF",
        type=["pdf"],
        key="resume_upload"
    )

    if uploaded_file is not None:

        if (
            st.session_state.filename != uploaded_file.name
            or not st.session_state.resume_text
        ):

            try:

                with st.spinner(
                    "Parsing and indexing document..."
                ):

                    resume_text = extract_resume(
                        uploaded_file
                    )

                if resume_text:

                    st.session_state.resume_text = resume_text

                    st.session_state.filename = uploaded_file.name

                    st.session_state.analysis_done = False

                    st.session_state.chat_history = []

                    st.success(
                        "Resume uploaded successfully!"
                    )

                else:

                    st.error(
                        "No readable text found in this PDF. "
                        "Try a text-based PDF."
                    )

            except Exception as error:

                st.error(
                    f"Resume processing error: {error}"
                )

    if st.session_state.resume_text:

        st.success(
            f"Resume Loaded: {st.session_state.filename}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Words",
            len(st.session_state.resume_text.split())
        )

        col2.metric(
            "Characters",
            len(st.session_state.resume_text)
        )

        col3.metric(
            "Detected Skills",
            len(
                extract_skills(
                    st.session_state.resume_text
                )
            )
        )

        st.subheader("Resume Preview")

        st.text_area(
            "Extracted Resume Content",
            value=st.session_state.resume_text,
            height=250
        )

    else:

        st.info(
            "Upload your resume PDF to begin your career analysis."
        )


# ======================================================
# 19. RESUME ANALYSIS
# ======================================================

elif page == "Resume Analysis":

    st.header("📊 Resume Quality & Job Matching")

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume in Dashboard first."
        )

    else:

        job_role = st.text_input(
            "Target Job Role",
            value=st.session_state.job_role,
            key="analysis_role"
        )

        job_description = st.text_area(
            "Paste Job Description",
            height=200,
            placeholder="Enter the complete job description..."
        )

        if st.button(
            "🚀 Analyze My Resume",
            type="primary"
        ):

            if not job_description.strip():

                st.warning(
                    "Please enter a job description."
                )

            else:

                with st.spinner(
                    "Analyzing resume..."
                ):

                    score, matched, missing = calculate_match(
                        st.session_state.resume_text,
                        job_description
                    )

                    checks, quality = check_resume_quality(
                        st.session_state.resume_text
                    )

                st.session_state.job_role = job_role

                st.session_state.job_description = job_description

                st.session_state.score = score

                st.session_state.matched = matched

                st.session_state.missing = missing

                st.session_state.quality_checks = checks

                st.session_state.quality = quality

                st.session_state.analysis_done = True

                save_history(
                    st.session_state.filename,
                    job_role,
                    score
                )

        if st.session_state.analysis_done:

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Job Match Score",
                f"{st.session_state.score}%"
            )

            col2.metric(
                "Resume Quality Score",
                f"{st.session_state.quality}%"
            )

            st.progress(
                min(
                    max(st.session_state.score / 100, 0),
                    1
                )
            )

            st.subheader("✅ Matched Skills")

            st.write(
                ", ".join(st.session_state.matched)
                if st.session_state.matched
                else "None identified"
            )

            st.subheader("⚠️ Missing Skills")

            st.write(
                ", ".join(st.session_state.missing)
                if st.session_state.missing
                else "None identified"
            )

            st.subheader("Resume Quality Checklist")

            for item, passed in st.session_state.quality_checks.items():

                if passed:

                    st.success(f"✓ {item}")

                else:

                    st.warning(f"Needs attention: {item}")

            st.subheader("🤖 AI Resume Improvement")

            if st.button(
                "Generate AI Resume Suggestions"
            ):

                with st.spinner(
                    "AI is reviewing your resume..."
                ):

                    suggestions = improve_resume(
                        st.session_state.resume_text
                    )

                st.markdown(suggestions)

            report = create_pdf_report(

                st.session_state.filename,

                st.session_state.job_role,

                st.session_state.score,

                st.session_state.matched,

                st.session_state.missing,

                st.session_state.quality

            )

            st.download_button(

                "📥 Download PDF Analysis Report",

                data=report,

                file_name="Career_Analysis_Report.pdf",

                mime="application/pdf"

            )


# ======================================================
# 20. INDEPENDENT SKILL GAP & ROADMAP
# ======================================================

elif page == "Skill Gap & Roadmap":

    st.header("📚 Skill Gap Analysis & Learning Roadmap")

    st.write(
        "Identify missing skills and create a personalized "
        "learning roadmap for your target career."
    )

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume in Dashboard first."
        )

    else:

        job_role = st.text_input(

            "Enter your target job role",

            value=st.session_state.job_role,

            key="roadmap_role"

        )

        job_description = st.text_area(

            "Paste Job Description",

            height=200,

            placeholder="Paste the company job requirements here..."

        )

        if st.button(

            "🔍 Analyze Skill Gaps & Generate Roadmap",

            type="primary"

        ):

            if not job_description.strip():

                st.warning(
                    "Please enter a job description."
                )

            else:

                with st.spinner(
                    "Identifying your skill gaps..."
                ):

                    score, matched, missing = calculate_match(

                        st.session_state.resume_text,

                        job_description

                    )

                st.session_state.job_role = job_role

                st.session_state.job_description = job_description

                st.session_state.score = score

                st.session_state.matched = matched

                st.session_state.missing = missing

                st.session_state.analysis_done = True

                st.divider()

                st.subheader("📊 Skill Gap Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Job Match Score",
                    f"{score}%"
                )

                col2.metric(
                    "Missing Skills",
                    len(missing)
                )

                st.progress(
                    min(max(score / 100, 0), 1)
                )

                st.subheader("✅ Matched Skills")

                if matched:

                    for skill in matched:

                        st.write(f"✓ {skill}")

                else:

                    st.info(
                        "No matching skills were identified."
                    )

                st.subheader("⚠️ Skills to Learn")

                if missing:

                    for skill in missing:

                        st.write(f"📌 {skill}")

                else:

                    st.success(
                        "All identified job skills are present "
                        "in your resume."
                    )

                if missing:

                    st.divider()

                    st.subheader(
                        "🚀 Your Personalized 8-Week Roadmap"
                    )

                    with st.spinner(
                        "AI is creating your learning roadmap..."
                    ):

                        roadmap = generate_roadmap(
                            missing,
                            job_role
                        )

                    st.markdown(roadmap)

                else:

                    st.info(
                        "You can use the AI Career Chatbot "
                        "for further career development suggestions."
                    )


# ======================================================
# 21. JOB RECOMMENDATIONS
# ======================================================

elif page == "Job Recommendations":

    st.header("💼 Recommended Job Roles")

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume first."
        )

    else:

        recommendations = recommend_roles(
            st.session_state.resume_text
        )

        st.write(
            "Job roles ranked by detected resume skill coverage."
        )

        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )

        top = recommendations.iloc[0]

        st.subheader("⭐ Top Recommended Role")

        st.success(
            f"{top['Job Role']} - "
            f"{top['Skill Coverage']}% skill coverage"
        )

        st.caption(
            "This is a skill-coverage estimate, not a prediction "
            "of hiring probability."
        )


# ======================================================
# 22. MULTIPLE JOB COMPARISON
# ======================================================

elif page == "Multiple Job Comparison":

    st.header("⚖️ Compare Multiple Job Opportunities")

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume first."
        )

    else:

        number_of_jobs = st.number_input(

            "Number of job descriptions",

            min_value=2,

            max_value=5,

            value=2

        )

        job_descriptions = []

        for i in range(int(number_of_jobs)):

            description = st.text_area(

                f"Job Description {i + 1}",

                height=150,

                key=f"comparison_job_{i}"

            )

            job_descriptions.append(description)

        if st.button(
            "Compare Job Opportunities",
            type="primary"
        ):

            results = []

            for i, description in enumerate(job_descriptions):

                if description.strip():

                    score, matched, missing = calculate_match(

                        st.session_state.resume_text,

                        description

                    )

                    results.append({

                        "Job": f"Job {i + 1}",

                        "Match Score": score,

                        "Matched Skills": ", ".join(matched),

                        "Missing Skills": ", ".join(missing)

                    })

            if results:

                comparison = pd.DataFrame(results)

                comparison = comparison.sort_values(

                    "Match Score",

                    ascending=False

                )

                st.dataframe(

                    comparison,

                    use_container_width=True,

                    hide_index=True

                )

                winner = comparison.iloc[0]

                st.success(

                    f"Highest matching job: {winner['Job']} "
                    f"with {winner['Match Score']}% match."

                )

            else:

                st.warning(
                    "Enter at least one job description."
                )


# ======================================================
# 23. AI INTERVIEWER
# ======================================================

elif page == "AI Interviewer":

    st.header("🎤 AI Technical Interviewer")

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume first."
        )

    else:

        job_role = st.text_input(

            "Interview Job Role",

            value=st.session_state.job_role,

            key="interview_role"

        )

        st.write(
            "Generate technical, project and HR interview questions."
        )

        if st.button(

            "Generate Interview Questions",

            type="primary"

        ):

            with st.spinner(
                "Preparing your interview..."
            ):

                interview = generate_interview(

                    st.session_state.resume_text,

                    job_role

                )

            st.session_state.interview_result = interview

        if st.session_state.interview_result:

            st.markdown(
                st.session_state.interview_result
            )


# ======================================================
# 24. AI CAREER CHATBOT
# ======================================================

elif page == "AI Career Chatbot":

    st.header("🤖 AI Career Assistant")

    if not st.session_state.resume_text:

        st.warning(
            "Upload your resume first."
        )

    else:

        st.write(
            "Ask questions about your resume, career, skills, "
            "projects, job opportunities and interviews."
        )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        question = st.chat_input(
            "Ask your career-related question..."
        )

        if question:

            st.session_state.chat_history.append({

                "role": "user",

                "content": question

            })

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Thinking..."):

                    answer = career_chat(

                        st.session_state.resume_text,

                        question,

                        st.session_state.job_description

                    )

                st.markdown(answer)

            st.session_state.chat_history.append({

                "role": "assistant",

                "content": answer

            })


# ======================================================
# 25. ANALYSIS HISTORY
# ======================================================

elif page == "Analysis History":

    st.header("🕒 Previous Analysis History")

    history = get_history()

    if history.empty:

        st.info(
            "No analysis history available yet."
        )

    else:

        st.dataframe(

            history,

            use_container_width=True,

            hide_index=True

        )

        st.subheader("Match Score History")

        chart_data = history.sort_values(
            "id"
        ).set_index("analysis_date")

        st.line_chart(
            chart_data["match_score"]
        )


# ======================================================
# 26. FOOTER
# ======================================================

st.divider()

st.markdown("""
<center>

🎯 Next-Gen RAG Career Coach & AI Interviewer

Resume Analysis | Career Guidance | Skill Development |
AI Interview Preparation

</center>
""", unsafe_allow_html=True)
