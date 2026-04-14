import streamlit as st
import pickle
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from scipy.sparse import hstack

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🔍",
    layout="centered",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global */
    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        line-height: 1.2;
    }
    .sub-title {
        font-size: 1rem;
        color: #94a3b8;
        text-align: center;
        margin-top: 4px;
        margin-bottom: 2rem;
    }

    /* Result cards */
    .result-card {
        padding: 2rem 1.5rem;
        border-radius: 16px;
        text-align: center;
        margin-top: 1.5rem;
        animation: fadeIn 0.5s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .result-fake {
        background: linear-gradient(135deg, #fef2f2, #fee2e2);
        border: 1.5px solid #fca5a5;
    }
    .result-real {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        border: 1.5px solid #86efac;
    }
    .result-icon { font-size: 3rem; margin-bottom: 0.5rem; }
    .result-label {
        font-size: 1.6rem;
        font-weight: 700;
    }
    .result-label-fake { color: #dc2626; }
    .result-label-real { color: #16a34a; }
    .result-conf {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 6px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.75rem;
        margin-top: 3rem;
        padding-bottom: 1rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load models (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model/fake_review_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, vectorizer, scaler


model, vectorizer, scaler = load_artifacts()


# ── Text cleaning (same as notebook) ────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)


# ── Prediction ───────────────────────────────────────────────────────────────
def predict_review(text: str):
    cleaned = clean_text(text)
    tfidf_features = vectorizer.transform([cleaned])
    review_length = np.array([[len(cleaned)]])
    scaled_length = scaler.transform(review_length)
    combined = hstack([tfidf_features, scaled_length])
    prediction = model.predict(combined)[0]
    probabilities = model.predict_proba(combined)[0]
    confidence = float(max(probabilities)) * 100
    return prediction, confidence


# ── UI ───────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🔍 Fake Review Detector</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Paste a product or restaurant review below and we\'ll tell you if it looks fake or genuine.</p>',
    unsafe_allow_html=True,
)

review_input = st.text_area(
    "Enter a review",
    height=180,
    placeholder="e.g. This place is absolutely amazing! Best food I've ever had in my entire life! 10/10 would recommend to everyone!",
    label_visibility="collapsed",
)

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    analyze_btn = st.button("🔎  Analyze Review", use_container_width=True, type="primary")

# ── Results ──────────────────────────────────────────────────────────────────
if analyze_btn:
    text = review_input.strip()
    if not text:
        st.warning("Please paste a review first.")
    elif len(text) < 20:
        st.warning("Review is too short — enter at least 20 characters for a reliable prediction.")
    else:
        with st.spinner("Analyzing..."):
            prediction, confidence = predict_review(text)

        if prediction == 1:
            st.markdown(f"""
            <div class="result-card result-fake">
                <div class="result-icon">⚠️</div>
                <div class="result-label result-label-fake">Likely Fake</div>
                <div class="result-conf">Confidence: {confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-real">
                <div class="result-icon">✅</div>
                <div class="result-label result-label-real">Looks Genuine</div>
                <div class="result-conf">Confidence: {confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        # Details expander
        with st.expander("📊 Details"):
            cleaned = clean_text(text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Original Length", f"{len(text)} chars")
            c2.metric("Cleaned Length", f"{len(cleaned)} chars")
            c3.metric("Words After Cleaning", len(cleaned.split()))

# ── Sidebar info ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.markdown(
        "This app uses a **Logistic Regression** model trained on **50,000 Yelp reviews** "
        "to detect whether a review appears fake or genuine."
    )
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Text is cleaned (lowercased, punctuation & numbers removed, stop words filtered)\n"
        "2. Converted to TF-IDF features (8,000 dimensions)\n"
        "3. Review length is scaled & appended\n"
        "4. Logistic Regression predicts the label"
    )
    st.markdown("---")
    st.markdown("**Model Accuracy:** `73.5%`")
    st.markdown(
        "**Note:** Labels are proxied from star ratings (1★ & 5★ = fake). "
        "This is a demo — not production-grade."
    )

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown('<div class="footer">Built with Streamlit · Model: Logistic Regression + TF-IDF</div>', unsafe_allow_html=True)
