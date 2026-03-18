import streamlit as st
import PyPDF2
import spacy
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

nltk.download("stopwords")

# Load NLP models
nlp = spacy.load("en_core_web_sm")
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")

# Skill database
SKILLS_DB = [
    "python","java","c++","machine learning","deep learning",
    "data science","nlp","sql","mongodb","cloud","aws",
    "html","css","javascript","react","nodejs",
    "git","linux","docker","kubernetes"
]

# ---------- FUNCTIONS ----------

def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PyPDF2.PdfReader(pdf_file)
    for page in reader.pages:
        text += page.extract_text()
    return text.lower()

def clean_text(text):
    doc = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and token.is_alpha
    ]
    return " ".join(tokens)

def extract_skills(text):
    skills = []
    for skill in SKILLS_DB:
        if skill in text:
            skills.append(skill)
    return list(set(skills))

def tfidf_similarity(resume_text, jd_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(score * 100, 2)

def semantic_similarity(resume_text, jd_text):
    emb1 = semantic_model.encode(resume_text, convert_to_tensor=True)
    emb2 = semantic_model.encode(jd_text, convert_to_tensor=True)
    score = util.cos_sim(emb1, emb2)[0][0].item()
    return round(score * 100, 2)

# ---------- STREAMLIT UI ----------

st.set_page_config(page_title="AI Resume Screening System", layout="wide")
st.title("📄 AI-Based Resume Screening & Skill Matching System")

jd_text = st.text_area("🧾 Paste Job Description Here", height=200)

uploaded_files = st.file_uploader(
    "📤 Upload Resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("🔍 Analyze Resumes"):

    if not jd_text or not uploaded_files:
        st.warning("Please upload resumes and job description.")
    else:
        results = []

        cleaned_jd = clean_text(jd_text)
        jd_skills = extract_skills(jd_text)

        for pdf in uploaded_files:
            raw_text = extract_text_from_pdf(pdf)
            cleaned_resume = clean_text(raw_text)

            resume_skills = extract_skills(raw_text)

            tfidf_score = tfidf_similarity(cleaned_resume, cleaned_jd)
            semantic_score = semantic_similarity(cleaned_resume, cleaned_jd)

            final_score = round((tfidf_score + semantic_score) / 2, 2)

            results.append({
                "Resume Name": pdf.name,
                "Extracted Skills": ", ".join(resume_skills),
                "TF-IDF Score (%)": tfidf_score,
                "Semantic Score (%)": semantic_score,
                "Final Match Score (%)": final_score
            })

        df = pd.DataFrame(results)
        df = df.sort_values(by="Final Match Score (%)", ascending=False)

        st.subheader("📊 Ranked Resume Results")
        st.dataframe(df, use_container_width=True)

        st.success("Analysis Completed Successfully!")
