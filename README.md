<div align="center">

# 🎬 IMDb Sentiment Analysis

### Did that plot twist leave you cheering—or reaching for the popcorn?

<img src="https://readme-typing-svg.demolab.com?font=Inter&weight=600&size=20&pause=1000&color=F5C518&center=true&vCenter=true&width=620&lines=Turning+movie+reviews+into+insight;A+little+NLP%2C+a+lot+of+opinions;Positive+or+negative%3F+Let+the+model+decide" alt="Animated text: turning movie reviews into insight" />

[![Python](https://img.shields.io/badge/Python-NLP-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Model-scikit--learn-orange?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Test accuracy](https://img.shields.io/badge/Test%20accuracy-86.44%25-brightgreen)](#-results-at-a-glance)

</div>

---

## 🍿 The idea

A movie review can say a lot in just a few words. This project uses natural language processing to classify IMDb reviews as **positive** or **negative**—and gives a hands-on look at how text becomes a machine-learning prediction.

The project notebook explores the balanced IMDb review dataset, builds a TF-IDF + Logistic Regression classifier, evaluates it on held-out reviews, and demonstrates an interactive Gradio experience.

## ✨ Results at a glance

| Evaluation | Result |
| --- | ---: |
| Reviews in dataset | 50,000 |
| Training / test split | 25,000 / 25,000 |
| Test accuracy | **86.44%** |

*These figures are from the project notebook's reported evaluation.*

## 🧠 How it works

1. **Clean the review:** extract readable text from HTML, lowercase it, trim whitespace, and remove non-alphanumeric characters.
2. **Turn words into features:** TF-IDF represents the text numerically, using up to 1,000 features.
3. **Predict the vibe:** Logistic Regression classifies the review as positive or negative.
4. **Check the result:** evaluate predictions on the held-out test set; the notebook also includes a classification report and confusion matrix.

## 🛠️ Built with

- Python
- scikit-learn (`TfidfVectorizer` and `LogisticRegression`)
- pandas and notebook-based data exploration
- Gradio for the interactive demo shown in the notebook

## 📂 Project status

The analysis and model workflow are documented in the notebook. The application and saved model artifacts are planned additions; they are **not in this repository yet**. Once those files are uploaded, setup and run instructions will be added here to match the actual app.

Planned files:

```text
app.py
requirement.txt
imdb-model.joblib
tfidf-mode.joblib
```

## 🎯 Why this project?

Because “I loved it” and “I wanted my two hours back” are more than opinions—they’re text data. This project is a small, approachable way to explore text preprocessing, feature extraction, classification, and model evaluation in one familiar domain.

---

<div align="center">

**Made for movie lovers, curious minds, and anyone who's ever argued about a one-star review.** 🍿

</div>
