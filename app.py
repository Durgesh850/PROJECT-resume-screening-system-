# app.py
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag
import io

# ---- UPDATED CUSTOM STYLE ----

st.markdown("""
<style>

/* Global page styling */
body, html {
    font-family: 'Inter', sans-serif;
}

/* Main container */
.main {
    background-color: #f4f6f9;
    padding: 0px 20px;
}

/* Sidebar */
.css-1d391kg {
    background-color: #ffffff !important;
}

/* Center & raise the main heading */
h1 {
    text-align: center !important;
    margin-top: -35px !important;  /* Pull upward */
    margin-bottom: 10px;
    font-size: 36px;
    font-weight: 800;
    color: #1f2937;
}

/* Also center h2 headers if needed */
h2 {
    text-align: center !important;
}

/* Paragraph text */
p, div, span {
    font-family: 'Inter', sans-serif;
    color: #374151;
    # color:white;
    font-size: 16px;
}

/* File uploader styling */
.stFileUploader {
    background: white;
    padding: 15px;
    border-radius: 10px;
    border: 1.5px solid #e5e7eb;
}

/* Text area */
textarea {
    border-radius: 10px !important;
    border: 1.5px solid #d1d5db !important;
    background-color: #ffffff !important;
    padding: 10px !important;
}

/* Buttons */
.stButton>button {
    background-color:rgb(0,0,238);
    color: white;
    padding: 10px 18px;
    font-size: 16px;
    border-radius: 10px;
    border: none;
    font-weight: 600;
    transition: 0.3s ease-in-out;
}

.stButton>button:hover {
    background-color: #1e3a8a;
}

/* Metric styling */
.css-12w0qpk {
    background-color: white;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.08);
    padding: 20px;
}

/* Alert boxes */
.stAlert {
    border-radius: 12px;
    padding: 16px;
}
            
 .about-title {
        font-size: 22px;
        font-weight: 700;
        color: #1a2b4c;
        margin-top: -10px;   /* Reduced top margin */
        margin-bottom: 8px;
    }

/* Chart container */
.plot-container {
    border-radius: 12px;
    background: white;
    padding: 20px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.06);
}

</style>
""", unsafe_allow_html=True)



# -- NLTK downloads (first run) --
# Use try/except to avoid re-downloading in repeated runs
nltk_resources = ["punkt", "stopwords", "averaged_perceptron_tagger"]
for res in nltk_resources:
    try:
        nltk.data.find(f"tokenizers/{res}")
    except LookupError:
        nltk.download(res)

# Page setup
st.set_page_config(page_title="Resume Screener", page_icon="📄", layout="wide")

st.title("📄 Resume Screening System")
st.markdown(
    "Upload your resume (PDF) and paste a job description to see how well they match. "
    "This uses **TF-IDF + Cosine Similarity** plus keyword overlap to give actionable suggestions."
)

with st.sidebar:
    st.header("About")
    st.info(
        """
        - Measures how your resume matches a job description.
        - Extracts top job keywords and checks which appear in your resume.
        - Helps you tailor your resume by showing missing terms.
        """
    )
    st.header("How it works")
    st.write(
        """
        1. Upload resume (PDF)  
        2. Paste job description  
        3. Click **Analyze Match**  
        4. Review score & suggested keywords
        """
    )

# -----------------------
# Helper functions
# -----------------------

def extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from each page of a PDF file robustly."""
    try:
        if isinstance(uploaded_file, io.BytesIO) or hasattr(uploaded_file, "read"):
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
        else:
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text_parts = []
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        text = "\n".join(text_parts)
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def clean_text(text: str) -> str:
    """Lowercase, remove non-alpha characters and collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_stopwords(text: str) -> str:
    """Tokenize and remove English stopwords."""
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text)
    filtered = [w for w in words if w not in stop_words and len(w) > 1]
    return " ".join(filtered)

def calculate_similarity_and_keywords(resume_text: str, job_description: str, top_k_keywords: int = 12):
    """
    Returns:
      similarity_score (float 0-100),
      resume_processed (str),
      job_processed (str),
      job_top_keywords (list of tuples (keyword, score)),
      resume_keyword_presence (dict keyword -> bool)
    """
    # Preprocess
    resume_processed = remove_stopwords(clean_text(resume_text))
    job_processed = remove_stopwords(clean_text(job_description))

    # TF-IDF on the two documents
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([resume_processed, job_processed])  # 0:resume 1:job

    # Cosine similarity (0..1) -> percentage
    score = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]) * 100

    # Extract top job keywords from job vector
    feature_names = vectorizer.get_feature_names_out()
    job_vector = tfidf_matrix[1].toarray()[0]
    # Get top indices
    top_n = min(top_k_keywords, len(feature_names))
    if top_n > 0:
        top_idx = job_vector.argsort()[::-1][:top_n]
        job_top_keywords = [(feature_names[i], round(job_vector[i], 4)) for i in top_idx]
    else:
        job_top_keywords = []

    # Check presence in resume (simple word presence test)
    resume_words = set(resume_processed.split())
    resume_keyword_presence = {kw: (kw in resume_words) for kw, _ in job_top_keywords}

    return round(score, 2), resume_processed, job_processed, job_top_keywords, resume_keyword_presence

# -----------------------
# Main app
# -----------------------

def main():
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
    job_description = st.text_area("Paste the job description", height=200)

    if st.button("Analyze Match"):
        if not uploaded_file:
            st.warning("Please upload your resume (PDF).")
            return
        if not job_description or job_description.strip() == "":
            st.warning("Please paste the job description.")
            return

        with st.spinner("Analyzing your resume..."):
            resume_text = extract_text_from_pdf(uploaded_file)
            if not resume_text:
                st.error("Could not extract usable text from the PDF. Try another PDF or copy/paste resume text.")
                return

            # Calculate similarity and keywords
            similarity_score, resume_processed, job_processed, job_top_keywords, resume_keyword_presence = calculate_similarity_and_keywords(
                resume_text, job_description, top_k_keywords=12
            )

        # Results header + metric
        st.subheader("Results")
        st.metric(label="Match Score", value=f"{similarity_score:.2f}%")

        # Gauge / bar
        fig, ax = plt.subplots(figsize=(7, 0.6))
        colors = ["#ff4b4b", "#ffa726", "#0f9d58"]
        color_index = min(int(similarity_score // 33), 2)
        ax.barh([0], [similarity_score], color=colors[color_index])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Match percentage")
        ax.set_yticks([])
        ax.set_title("Resume — Job Match")
        st.pyplot(fig)

        # Interpret score
        if similarity_score < 40:
            st.warning("Low Match — consider tailoring your resume more closely to the job description.")
        elif similarity_score < 70:
            st.info("Good Match — your resume aligns fairly well, but there's room for improvement.")
        else:
            st.success("Excellent Match — your resume strongly aligns with this job description!")

        # Show top job keywords and presence
        st.markdown("### 🔑 Top job keywords (from job description)")
        if job_top_keywords:
            cols = st.columns([1, 1, 1])  # small layout
            # Display keywords with presence indicator
            rows = []
            present = []
            missing = []
            for kw, score in job_top_keywords:
                present_flag = resume_keyword_presence.get(kw, False)
                rows.append((kw, score, present_flag))
                if present_flag:
                    present.append(kw)
                else:
                    missing.append(kw)

            # Show present vs missing lists
            st.write(f"**Present in resume:** {len(present)}  •  **Missing in resume:** {len(missing)}")
            if present:
                st.write("Present — consider emphasising these with context (projects, metrics):")
                st.write(", ".join(present))
            if missing:
                st.write("Missing — consider adding/wording your resume to include these (if true):")
                st.write(", ".join(missing))

            # Show a small table of top keywords and TF-IDF scores
            import pandas as pd
            df = pd.DataFrame(rows, columns=["keyword", "tfidf_score", "in_resume"])
            st.dataframe(df)
        else:
            st.info("No distinct keywords were found in the job description (after filtering).")

        # Small suggestions
        st.markdown("### ✍️ Suggestions to improve match")
        suggestions = []
        if similarity_score < 40:
            suggestions.append("Tailor your resume: add role-specific keywords from the job description into your skills and experience bullets.")
            suggestions.append("Quantify achievements where possible (metrics, outcomes).")
            suggestions.append("Mirror wording from the JD when it's accurate for your experience (e.g., 'data pipelines' vs 'ETL').")
        elif similarity_score < 70:
            suggestions.append("Add or emphasize 2–4 missing keywords from the job description in your experience or skills.")
            suggestions.append("Show direct examples (single-line bullets) that match job responsibilities.")
        else:
            suggestions.append("Great match — double-check formatting and ensure keywords appear naturally inside accomplishments (not just in a 'skills' list).")

        for s in suggestions:
            st.write("•", s)

if __name__ == "__main__":
    main()
