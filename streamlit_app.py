"""
==============================================================
  📧 Spam Email Detector — Streamlit Demo Application
  Project: AI and Data Science — Spam Detection using ML
  Author : University AI/DS Project
==============================================================
  HOW TO RUN:
    1. Install dependencies:
       pip install streamlit pandas scikit-learn nltk
    2. Run the app:
       streamlit run streamlit_app.py
    3. Open browser at: http://localhost:8501
==============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import time
import pickle
from pathlib import Path

# ── Scikit-learn ──
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── NLTK ──
import nltk
try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

# ══════════════════════════════════════════════
#   PAGE CONFIG
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="Spam Email Detector — AI Project",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════
#   CUSTOM CSS STYLING
# ══════════════════════════════════════════════
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0f1117; }

    /* Custom result boxes */
    .spam-box {
        background: linear-gradient(135deg, #ff4444, #cc0000);
        border-radius: 15px;
        padding: 25px;
        text-align: center;
        color: white;
        font-size: 28px;
        font-weight: bold;
        margin: 10px 0;
        box-shadow: 0 8px 32px rgba(255, 68, 68, 0.4);
        animation: pulse 1.5s infinite;
    }
    .ham-box {
        background: linear-gradient(135deg, #00c851, #007e33);
        border-radius: 15px;
        padding: 25px;
        text-align: center;
        color: white;
        font-size: 28px;
        font-weight: bold;
        margin: 10px 0;
        box-shadow: 0 8px 32px rgba(0, 200, 81, 0.4);
    }
    @keyframes pulse {
        0%   { box-shadow: 0 8px 32px rgba(255, 68, 68, 0.4); }
        50%  { box-shadow: 0 8px 48px rgba(255, 68, 68, 0.8); }
        100% { box-shadow: 0 8px 32px rgba(255, 68, 68, 0.4); }
    }
    .metric-card {
        background: #1e2029;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #667eea;
        margin: 5px 0;
    }
    .info-box {
        background: #1a1d2e;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #333;
        margin: 10px 0;
    }
    /* Header */
    h1 { color: #ffffff !important; }
    .stTextArea textarea {
        background-color: #1e2029 !important;
        color: #ffffff !important;
        border: 2px solid #667eea !important;
        border-radius: 10px !important;
        font-size: 16px !important;
    }
    /* Sidebar */
    .css-1d391kg { background-color: #1a1d2e; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#   DATA & MODEL (Cached for performance)
# ══════════════════════════════════════════════
@st.cache_data
def load_data():
    """Load the SMS Spam dataset."""
    url = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'
    try:
        df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
        st.session_state['data_source'] = 'UCI Repository (Online)'
    except Exception:
        # Fallback sample data
        sample_spam = [
            "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!",
            "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry",
            "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM",
            "Congratulations ur awarded 500 of bonus points, call 09061743810 Landline",
            "England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077",
            "Important information about your account. Call 08001 right now! Free limited offer!",
            "You are a winner U have been specially selected 2 receive £1000 cash or a 4* holiday",
            "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575",
            "URGENT! Your Mobile No was awarded a £2,000 Bonus Caller Prize on 10/06/03",
            "Had your mobile 11 mths+? Update for FREE to latest Camera/Video/MP3 mobile!",
            "Congratulations! You won a free iPhone. Click here now to claim!",
            "FREE: Your mobile phone needs an update. Click here to update and win $500.",
            "Your bank account will be closed. Verify your details at www.bank-secure.com now",
            "HOT SINGLES in your area! Text FLIRT to 88800",
            "Earn £300 daily working from home! No experience needed! Call 09090",
        ] * 30
        sample_ham = [
            "Hey how are you doing today?",
            "I will be late for the meeting, sorry",
            "Can you pick up some groceries on your way home?",
            "Happy birthday! Hope you have a great day",
            "The project deadline is next Friday",
            "Are you coming to the party tonight?",
            "I just finished reading that book you recommended",
            "Let me know when you arrive at the airport",
            "Can we reschedule our meeting to Thursday?",
            "Thanks for your help yesterday, I really appreciate it",
            "The weather is beautiful today, shall we go for a walk?",
            "I think I left my keys at your place",
            "Did you watch the game last night?",
            "The new restaurant downtown is amazing, we should try it",
            "Please send me the report when you get a chance",
        ] * 80
        df = pd.DataFrame({
            'label': ['spam'] * len(sample_spam) + ['ham'] * len(sample_ham),
            'message': sample_spam + sample_ham
        })
        st.session_state['data_source'] = 'Built-in Sample Data'

    df['label_num'] = df['label'].map({'spam': 1, 'ham': 0})
    return df


@st.cache_resource
def train_model(model_choice='Naive Bayes'):
    """Train the spam detection model and return model + vectorizer."""
    df = load_data()

    # Preprocessing
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()

    def clean_text(text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
        return ' '.join(words)

    df['cleaned'] = df['message'].apply(clean_text)

    X = df['cleaned']
    y = df['label_num']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    model_map = {
        'Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Support Vector Machine': LinearSVC(max_iter=1000)
    }

    model = model_map[model_choice]
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'report': classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], output_dict=True),
        'confusion': confusion_matrix(y_test, y_pred),
        'n_train': len(X_train),
        'n_test': len(X_test),
    }

    return model, tfidf, metrics, clean_text


def predict_message(message, model, vectorizer, clean_fn):
    """Predict if a message is spam or ham."""
    cleaned = clean_fn(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    confidence = None
    try:
        proba = model.predict_proba(vec)[0]
        confidence = max(proba) * 100
        spam_prob = proba[1] * 100
    except:
        spam_prob = 100 if pred == 1 else 0
    return pred, spam_prob, cleaned


# ══════════════════════════════════════════════
#   SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Model Settings")
    st.markdown("---")
    model_choice = st.selectbox(
        "🤖 Choose Algorithm",
        ["Naive Bayes", "Logistic Regression", "Support Vector Machine"],
        help="Naive Bayes is fast and accurate. LR and SVM may be slightly more precise."
    )

    st.markdown("---")
    st.markdown("### 📚 About This Project")
    st.info(
        "**AI & Data Science Project**\n\n"
        "This application uses Machine Learning to detect spam messages.\n\n"
        "**Algorithm:** " + model_choice + "\n\n"
        "**Dataset:** SMS Spam Collection\n\n"
        "**Features:** TF-IDF Vectorization"
    )

    st.markdown("---")
    st.markdown("### 🛠️ Tech Stack")
    st.markdown("""
    - 🐍 Python 3.x
    - 🤖 Scikit-learn
    - 📊 Pandas / NumPy
    - 🌐 Streamlit
    - 📝 NLTK
    """)

    st.markdown("---")
    show_details = st.checkbox("📊 Show Model Details", value=True)


# ══════════════════════════════════════════════
#   LOAD MODEL
# ══════════════════════════════════════════════
with st.spinner("🔄 Training model... please wait"):
    model, vectorizer, metrics, clean_fn = train_model(model_choice)


# ══════════════════════════════════════════════
#   MAIN HEADER
# ══════════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding: 20px 0'>
    <h1 style='font-size:42px; color:#ffffff'>📧 Spam Email Detector</h1>
    <p style='font-size:18px; color:#aaaaaa'>Powered by Machine Learning • AI & Data Science Project</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ══════════════════════════════════════════════
#   MAIN DEMO SECTION
# ══════════════════════════════════════════════
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("### ✍️ Enter a Message to Analyze")

    # Quick example buttons
    st.markdown("**Quick Examples:**")
    ex_cols = st.columns(4)
    example_messages = {
        "🚨 Spam 1": "CONGRATULATIONS! You have won a FREE iPhone! Click here to claim NOW!",
        "🚨 Spam 2": "URGENT: Your bank account suspended. Verify at www.bank-verify.com immediately!",
        "✅ Ham 1":  "Hey, are you coming to the study group tonight at 7pm?",
        "✅ Ham 2":  "Please submit your assignment by Friday. Let me know if you have questions."
    }
    for i, (label, msg) in enumerate(example_messages.items()):
        if ex_cols[i].button(label, use_container_width=True):
            st.session_state['input_text'] = msg

    user_input = st.text_area(
        "Type or paste a message:",
        value=st.session_state.get('input_text', ''),
        height=150,
        placeholder="Type your message here...\nExample: Congratulations! You won a free prize!",
        key="user_message"
    )

    analyze_btn = st.button("🔍 Analyze Message", type="primary", use_container_width=True)

with col2:
    st.markdown("### 📊 Model Performance")
    acc  = metrics['accuracy'] * 100
    prec = metrics['report']['Spam']['precision'] * 100
    rec  = metrics['report']['Spam']['recall'] * 100
    f1   = metrics['report']['Spam']['f1-score'] * 100

    m1, m2 = st.columns(2)
    m1.metric("🎯 Accuracy",  f"{acc:.1f}%")
    m2.metric("🔎 Precision", f"{prec:.1f}%")
    m3, m4 = st.columns(2)
    m3.metric("📡 Recall",    f"{rec:.1f}%")
    m4.metric("⚖️ F1-Score",  f"{f1:.1f}%")

    st.markdown(f"""
    <div class='metric-card'>
    <b>Model:</b> {model_choice}<br>
    <b>Training:</b> {metrics['n_train']:,} samples<br>
    <b>Testing:</b> {metrics['n_test']:,} samples<br>
    <b>Status:</b> ✅ Ready
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
#   PREDICTION RESULT
# ══════════════════════════════════════════════
if analyze_btn:
    if not user_input.strip():
        st.warning("⚠️ Please enter a message to analyze.")
    else:
        with st.spinner("🧠 Analyzing..."):
            time.sleep(0.5)  # small delay for UX effect
            pred, spam_prob, cleaned = predict_message(user_input, model, vectorizer, clean_fn)

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")

        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            if pred == 1:
                st.markdown(f"""
                <div class='spam-box'>
                    🚨 SPAM DETECTED!<br>
                    <span style='font-size:18px'>This message appears to be SPAM</span>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"**⚠️ Spam Probability:** {spam_prob:.1f}%")
                st.progress(int(spam_prob))
            else:
                st.markdown(f"""
                <div class='ham-box'>
                    ✅ SAFE MESSAGE<br>
                    <span style='font-size:18px'>This message appears to be legitimate</span>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"**🛡️ Ham Confidence:** {100-spam_prob:.1f}%")
                st.progress(int(100 - spam_prob))

        with res_col2:
            st.markdown("**Analysis Details:**")
            st.markdown(f"""
            <div class='info-box'>
            <b>Original length:</b> {len(user_input)} chars<br>
            <b>Word count:</b> {len(user_input.split())}<br>
            <b>After cleaning:</b> {len(cleaned.split())} words<br>
            <b>CAPS ratio:</b> {sum(c.isupper() for c in user_input)/max(len(user_input),1)*100:.1f}%<br>
            <b>Exclamations:</b> {user_input.count('!')}<br>
            <b>Classifier:</b> {model_choice}
            </div>
            """, unsafe_allow_html=True)

        with st.expander("🔬 See Preprocessed Text"):
            st.code(f"Original : {user_input}\n\nCleaned  : {cleaned}")


# ══════════════════════════════════════════════
#   MODEL DETAILS SECTION
# ══════════════════════════════════════════════
if show_details:
    st.markdown("---")
    st.markdown("## 📈 Model Details & Insights")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "📉 Confusion Matrix", "📋 Full Report", "🎓 How It Works"])

    with tab1:
        df = load_data()
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Messages", f"{len(df):,}")
        col2.metric("Spam Messages",  f"{(df['label']=='spam').sum():,}")
        col3.metric("Ham Messages",   f"{(df['label']=='ham').sum():,}")
        st.bar_chart(df['label'].value_counts())

        with st.expander("👀 Sample Messages"):
            st.dataframe(
                df[['label', 'message']].sample(10, random_state=42).reset_index(drop=True),
                use_container_width=True
            )

    with tab2:
        cm = metrics['confusion']
        cm_df = pd.DataFrame(
            cm,
            index=['Actual Ham', 'Actual Spam'],
            columns=['Predicted Ham', 'Predicted Spam']
        )
        st.markdown("**Confusion Matrix:**")
        st.dataframe(cm_df.style.background_gradient(cmap='Blues'), use_container_width=True)
        st.markdown(f"""
        | | Count |
        |---|---|
        | ✅ True Negatives (Ham correctly identified) | **{cm[0][0]}** |
        | ✅ True Positives (Spam correctly caught) | **{cm[1][1]}** |
        | ⚠️ False Positives (Ham wrongly flagged) | **{cm[0][1]}** |
        | ❌ False Negatives (Spam that slipped through) | **{cm[1][0]}** |
        """)

    with tab3:
        report = metrics['report']
        report_df = pd.DataFrame(report).transpose().round(3)
        st.dataframe(report_df.style.background_gradient(cmap='RdYlGn', subset=['precision','recall','f1-score']),
                     use_container_width=True)

    with tab4:
        st.markdown("""
        ### 🧠 How Naive Bayes Works for Spam Detection

        **Step 1: Training Phase**
        - Feed thousands of labeled messages (spam/ham) to the model
        - The model learns which words appear frequently in spam vs ham

        **Step 2: Probability Calculation**
        - For a new message, the model calculates:
        - P(spam | words in message) — probability it's spam
        - P(ham | words in message) — probability it's ham

        **Step 3: Classification**
        - If P(spam) > P(ham) → classify as SPAM
        - If P(ham) > P(spam) → classify as HAM

        **Why TF-IDF?**
        - **TF** (Term Frequency): How often a word appears in this message
        - **IDF** (Inverse Document Frequency): How rare the word is overall
        - Words like "free" and "win" are rare in ham → high spam score
        - Words like "meeting" and "tomorrow" → high ham score

        **Why Naive Bayes is great for spam:**
        - Fast training and prediction
        - Works well with small datasets
        - Naturally handles text classification
        - Interpretable results
        """)


# ══════════════════════════════════════════════
#   BATCH TESTING
# ══════════════════════════════════════════════
st.markdown("---")
with st.expander("🔄 Batch Test — Try Multiple Messages"):
    st.markdown("Enter multiple messages (one per line) to classify all at once:")
    batch_input = st.text_area(
        "Messages (one per line):",
        value="Congratulations! You won £500 cash!\nHey, are you free for lunch tomorrow?\nFREE ENTRY to win a car! Call now!\nReminder: Project deadline is tomorrow at 9am.",
        height=120
    )
    if st.button("🔍 Analyze All Messages"):
        lines = [l.strip() for l in batch_input.split('\n') if l.strip()]
        results_list = []
        for line in lines:
            pred, spam_prob, _ = predict_message(line, model, vectorizer, clean_fn)
            results_list.append({
                'Message': line[:60] + '...' if len(line) > 60 else line,
                'Result':  '🚨 SPAM' if pred == 1 else '✅ HAM',
                'Spam %':  f'{spam_prob:.1f}%'
            })
        st.dataframe(pd.DataFrame(results_list), use_container_width=True)


# ══════════════════════════════════════════════
#   FOOTER
# ══════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#666; padding:15px'>
    <p>📧 Spam Email Detector • AI & Data Science Project • Built with Python & Streamlit</p>
    <p>Model: Scikit-learn • Dataset: SMS Spam Collection (UCI ML Repository)</p>
</div>
""", unsafe_allow_html=True)
