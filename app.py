import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import os
from bs4 import BeautifulSoup
import plotly.express as px

# Configure Streamlit page
st.set_page_config(
    page_title="The Screening Room Ledger",
    page_icon="🎬",
    layout="wide"
)

# Custom Indie Film Archive Theme Styles
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,300;0,400;1,300&family=IBM+Plex+Sans:wght@300;400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,300;0,6..72,400;1,6..72,300;1,6..72,400&display=swap');

    /* Theme Overrides */
    .stApp {
        background-color: #111214;
        color: #ece8df;
        font-family: 'IBM Plex Sans', sans-serif;
    }
    
    /* Typography */
    h1, h2, h3, .serif-header {
        font-family: 'Newsreader', serif;
        color: #ece8df;
        font-weight: 300;
        letter-spacing: -0.02em;
    }
    
    .mono-text {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
    }
    
    /* Custom Accents & Borders */
    .brass-accent {
        color: #d4a24c;
    }
    
    hr {
        border-color: rgba(236, 232, 223, 0.15) !important;
    }
    
    .stButton>button {
        background-color: #181a1f !important;
        color: #ece8df !important;
        border: 1px solid #d4a24c !important;
        border-radius: 2px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.85rem !important;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #d4a24c !important;
        color: #111214 !important;
        box-shadow: 0 0 10px rgba(212, 162, 76, 0.3);
    }
    
    /* Border Box styling */
    .ledger-card {
        background-color: #181a1f;
        border: 1px solid rgba(236, 232, 223, 0.1);
        padding: 1.5rem;
        border-radius: 4px;
        margin-bottom: 1.5rem;
    }
    
    /* Animation and preferences */
    @media (prefers-reduced-motion: no-preference) {
        .fade-in {
            animation: fadeIn 0.8s ease-out;
        }
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(5px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Helper function to preprocess incoming reviews precisely like the training data
def clean_text(text):
    if not isinstance(text, str):
        return ""
    # BeautifulSoup HTML/tag stripping with exact space delimiter
    soup = BeautifulSoup(text, 'html.parser')
    text = soup.get_text(" ")
    text = text.lower().strip()
    # Aligned with alphanumeric and spacing cleanup
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# Load Model Artifacts with caching
@st.cache_resource(show_spinner=True)
def load_artifacts(model_path=None, tfidf_path=None):
    # Check possible default root locations first if no uploads are explicitly supplied
    default_model = 'imdb-model.joblib' if os.path.exists('imdb-model.joblib') else 'model.joblib'
    default_tfidf = 'imdb-tfidf.joblib' if os.path.exists('imdb-tfidf.joblib') else 'tfidf.joblib'
    
    m_file = model_path or (default_model if os.path.exists(default_model) else None)
    t_file = tfidf_path or (default_tfidf if os.path.exists(default_tfidf) else None)
    
    if not m_file:
        return None, None, "Artifacts not located. Use the sidebar fallback uploaders."
    
    try:
        loaded_model = joblib.load(m_file)
        # If a full scikit-learn Pipeline was uploaded/saved
        if hasattr(loaded_model, 'predict') and hasattr(loaded_model, 'named_steps'):
            return loaded_model, None, "Pipeline"
        
        # Otherwise standalone model & vectorizer pairs
        if t_file:
            loaded_tfidf = joblib.load(t_file)
            return loaded_model, loaded_tfidf, "Standalone Pair"
        else:
            return None, None, "Vectorizer artifact file is missing."
    except Exception as e:
        return None, None, f"Error loading files: {str(e)}"

# --- Layout & Navigation ---
st.markdown('<h1 class="fade-in">🎬 THE SCREENING ROOM LEDGER</h1>', unsafe_allow_html=True)
st.markdown('<p class="mono-text brass-accent">[LATE-NIGHT PROJECTION ROOM INFERENCE CONSOLE]</p>', unsafe_allow_html=True)

# Sidebar - Artifact Loading Setup
with st.sidebar:
    st.markdown('<h3 class="serif-header">Ledger Controls</h3>', unsafe_allow_html=True)
    st.write("The system automatically searches for default model weights, but you can override or upload them below:")
    
    uploaded_model_file = st.file_uploader("Upload Model (.joblib/.pkl)", type=['joblib', 'pkl'])
    uploaded_tfidf_file = st.file_uploader("Upload Vectorizer (.joblib/.pkl)", type=['joblib', 'pkl'])
    
    st.markdown("--- ")
    st.markdown("**App Status**")
    
# Load artifacts
clf, vec, load_status = load_artifacts(uploaded_model_file, uploaded_tfidf_file)

# Render Status Strip
status_col1, status_col2, status_col3 = st.columns(3)
with status_col1:
    st.metric("Artifact System State", "Active" if clf else "Offline", delta_color="off")
with status_col2:
    st.metric("Mode Detected", load_status if clf else "None", delta_color="off")
with status_col3:
    st.metric("Preprocessing Parity", "Enforced (BS4/Regex)", delta_color="off")

if not clf:
    st.error("⚠️ Unable to bind classification models. Please verify 'imdb-model.joblib' exists or use the Sidebar to upload custom files.")
    st.stop()

# Main Dashboard Tabs
tab1, tab2 = st.tabs(["Single Review Desk", "Batch Screening Ledger"])

# Tab 1: Single Review Desk
with tab1:
    st.markdown('<h2 class="serif-header">Review Examination</h2>', unsafe_allow_html=True)
    
    # Presets
    preset_dict = {
        "Select a Classic Preset...": "",
        "Classic Rave Review": "Absolutely a masterpieces! The cinematography, the raw emotion, and acting are stellar.",
        "Disheartened Sigh": "A pretentious and risible attempt at cinema. Boring direction and wasted cast potential.",
        "Mixed Feelings": "The first half was incredibly interesting, but it loses direction and becomes quite standard by the end."
    }
    preset_choice = st.selectbox("Archive Presets", list(preset_dict.keys()))
    
    review_input = st.text_area(
        "Enter Movie Review Text:", 
        value=preset_dict[preset_choice] if preset_choice else "", 
        placeholder="Type something...",
        height=150
    )
    
    if st.button("Run Ledger Inference"):
        if review_input.strip() == "":
            st.warning("Please write something to evaluate.")
        else:
            clean_rev = clean_text(review_input)
            
            # Execute Vectorization & Prediction
            if vec is not None:  # Standalone pair
                v_text = vec.transform([clean_rev])
                prob = clf.predict_proba(v_text)[0]
                pred = clf.predict(v_text)[0]
            else:  # Pipeline mode
                prob = clf.predict_proba([clean_rev])[0]
                pred = clf.predict([clean_rev])[0]
                
            # Visualize polarity result
            badge_color = "#d4a24c" if pred == 1 else "#ef4444"
            badge_text = "POSITIVE" if pred == 1 else "NEGATIVE"
            
            st.markdown(f"""
                <div class="ledger-card">
                    <h4 class="mono-text" style="margin:0;">CLASSIFICATION DECISION</h4>
                    <span style="background-color:{badge_color}; color:#111214; padding:0.4rem 1rem; border-radius:2px; font-weight:bold; font-size:1.2rem; display:inline-block; margin-top:0.5rem;">
                        {badge_text}
                    </span>
                </div>
            """, unsafe_allow_html=True)
            
            # Plotly probability bar chart
            prob_df = pd.DataFrame({
                'Sentiment': ['Negative', 'Positive'],
                'Confidence': [prob[0], prob[1]]
            })
            fig = px.bar(
                prob_df, 
                x='Confidence', 
                y='Sentiment', 
                orientation='h',
                color='Sentiment',
                color_discrete_map={'Negative': '#ef4444', 'Positive': '#d4a24c'},
                template='plotly_dark'
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=220,
                showlegend=False,
                xaxis_range=[0, 1]
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Preprocessing Details
            with st.expander("Inspect Cleaned Text Transmitted to Vectorizer"):
                st.code(clean_rev, language="text")

# Tab 2: Batch Screening Ledger
with tab2:
    st.markdown('<h2 class="serif-header">Batch Review Ingestion</h2>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Ingest CSV or Parquet Ledger", type=['csv', 'parquet'])
    
    if uploaded_file:
        # Read the file accordingly
        if uploaded_file.name.endswith('.csv'):
            df_batch = pd.read_csv(uploaded_file)
        else:
            df_batch = pd.read_parquet(uploaded_file)
            
        st.success(f"Successfully ingested ledger with {len(df_batch)} reviews.")
        
        # Column Selection
        col_candidates = [col for col in df_batch.columns if df_batch[col].dtype == 'object']
        selected_col = st.selectbox("Select Review Text Column:", col_candidates if col_candidates else df_batch.columns)
        
        if st.button("Process Batch Inferences"):
            with st.spinner("Processing ledger lines..."):
                # Perform batch cleanup
                cleaned_series = df_batch[selected_col].apply(clean_text)
                
                if vec is not None:
                    batch_vectors = vec.transform(cleaned_series)
                    predictions = clf.predict(batch_vectors)
                    probabilities = clf.predict_proba(batch_vectors)
                else:
                    predictions = clf.predict(cleaned_series)
                    probabilities = clf.predict_proba(cleaned_series)
                
                df_batch['Cleaned Text'] = cleaned_series
                df_batch['Predicted Label'] = predictions
                df_batch['Predicted Sentiment'] = df_batch['Predicted Label'].map({0: 'Negative', 1: 'Positive'})
                df_batch['Confidence (Positive)'] = [round(p[1], 4) for p in probabilities]
                df_batch['Confidence (Negative)'] = [round(p[0], 4) for p in probabilities]
                
                # Layout batch statistics and visual charts
                bc1, bc2 = st.columns([1, 2])
                with bc1:
                    st.markdown("#### Label Distribution")
                    distribution = df_batch['Predicted Sentiment'].value_counts()
                    st.dataframe(distribution)
                
                with bc2:
                    fig_dist = px.histogram(
                        df_batch, 
                        x='Predicted Sentiment', 
                        color='Predicted Sentiment',
                        color_discrete_map={'Negative': '#ef4444', 'Positive': '#d4a24c'},
                        template='plotly_dark'
                    )
                    fig_dist.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=250)
                    st.plotly_chart(fig_dist, use_container_width=True)
                
                # Table preview and Download
                st.markdown("#### Scored Ledger Preview")
                st.dataframe(df_batch.head(100))
                
                csv_data = df_batch.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Complete Scored Ledger",
                    data=csv_data,
                    file_name="scored_film_ledger.csv",
                    mime="text/csv"
                )
