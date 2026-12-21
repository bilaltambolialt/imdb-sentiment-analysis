<div align="center">

# 🎬 IMDb Sentiment Analysis

### The Screening Room Ledger

<img src="https://readme-typing-svg.demolab.com?font=Georgia&weight=500&size=22&pause=1100&color=D4A24C&center=true&vCenter=true&width=720&lines=Some+reviews+deserve+a+standing+ovation.;Some+deserve+the+walkout.;Drop+a+review.+See+which+way+the+credits+roll." alt="Animated movie-review sentiment tagline" />

**A cinematic little NLP app for deciding whether a movie review is feeling the love—or asking for its two hours back.**

[![Built with Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-NLP-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Model-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Notebook accuracy](https://img.shields.io/badge/Notebook%20accuracy-86.44%25-2E8B57)](#-the-model-behind-the-magic)

</div>

---

## 🍿 Welcome to the screening room

Paste a review and get a **positive or negative** prediction, or bring a whole CSV/Parquet file and screen reviews in batches. The Streamlit interface pairs a moody, late-night cinema look with a straightforward text-classification workflow.

> “A masterpiece!” — the model leans positive.  
> “I want those two hours back.” — probably not a five-star night.

## ✨ What you can do

| At the desk | In the ledger |
| --- | --- |
| Try a review or pick a built-in sample | Upload a CSV or Parquet file of reviews |
| See positive/negative predictions and model scores | Choose the column containing review text |
| Inspect the cleaned text sent to the model | Explore label counts and a chart, then download scored results |

The app also shows whether the model artifacts loaded and whether it is running a standalone model/vectorizer pair or a full scikit-learn pipeline.

## 🎞️ The model behind the magic

The notebook trains a **TF-IDF + Logistic Regression** classifier on Stanford's IMDb movie-review dataset. Its reported test accuracy is **86.436%** on 25,000 held-out reviews (the dataset has 25,000 training and 25,000 test examples, balanced across positive and negative labels).

The text preparation removes HTML, lowercases and trims the review, then removes non-alphanumeric punctuation. TF-IDF uses up to 1,000 features. The notebook includes a classification report and confusion matrix; its accuracy is a notebook result, not a guarantee for every review or domain.

## 🚀 Run it locally

```bash
git clone https://github.com/bilaltambolialt/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
python -m venv .venv
```

Activate the virtual environment, then install and launch:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
streamlit run app.py
```

The app looks for the model files in the repository root. The current artifacts are `imdb-model.joblib` and `imdb-tfidf.joblib`.

## ☁️ Put it on Streamlit Community Cloud

1. Push the project to a GitHub repository your Streamlit account can access.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the repository.
3. Select the `main` branch and set the app file to `app.py`.
4. Deploy. Keep `requirements.txt` and both `.joblib` artifacts in the repository root so the app can find them.

A live-demo link will be added here after deployment.

## 🗂️ What's in the repo

```text
.
├── app.py                 # Streamlit single-review and batch-screening app
├── imdb-model.joblib      # Trained Logistic Regression classifier
├── imdb-tfidf.joblib      # Fitted TF-IDF vectorizer
├── imdb_nlp.ipynb         # Data exploration, training, and evaluation
├── requirements.txt       # Python dependencies
└── README.md
```

## 🧰 Built with

**Streamlit** · **Python** · **scikit-learn** · **TF-IDF** · **Logistic Regression** · **pandas** · **Plotly** · **Beautiful Soup**

## ⚠️ A note about model files

Joblib model files use Python pickle-based serialization. Only load model files from sources you trust. The app's sidebar accepts model uploads; avoid exposing that upload path to untrusted visitors on a public deployment unless it is restricted to trusted users.

---

<div align="center">

**For the movie lovers, the review readers, and the friends who always stay through the credits.** 🍿🎞️

</div>
