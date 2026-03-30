# Sentiment Analysis using NLP Pipeline & ML Models

**Data Science Internship – February 2026**  
A complete end-to-end Sentiment Analysis system built using NLP preprocessing, feature engineering, and multiple Machine Learning models.

---

## 📌 Project Overview

This project transforms raw movie review text into sentiment predictions (Positive / Negative / Neutral) using a full NLP pipeline. Multiple ML models are trained, evaluated, and compared to identify the best performing combination of vectorizer and classifier.

---

## 📂 Repository Structure

```
📦 sentiment-analysis-nlp
 ┣ 📓 sentiment_analysis_final.ipynb   ← Main notebook (all tasks + outputs)
 ┗ 📄 README.md                        ← This file
```

---

## 🗂️ Dataset

| Property | Details |
|----------|---------|
| Source | [IMDb Movie Reviews – Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) |
| Type | Text with sentiment labels |
| Classes | Positive · Negative · Neutral |
| Built-in sample | 40 reviews (runs without Kaggle download) |

> To use the full 50,000-review Kaggle dataset, download `IMDB Dataset.csv`, upload it to Colab, and uncomment the `pd.read_csv()` line in Cell 2.

---

## 🔁 Pipeline Flow

```
Raw Text
   ↓
NLP Preprocessing
(URLs → Emojis → Lowercase → Repeated chars → Punctuation → Numbers → Tokenize → Stopwords → Lemmatize)
   ↓
Feature Engineering
(Bag of Words  |  TF-IDF  — both with bigrams)
   ↓
Model Training
(Logistic Regression | Naive Bayes | Decision Tree | Random Forest)
   ↓
Evaluation
(Accuracy · Precision · Recall · F1 Score · Confusion Matrix)
   ↓
Comparison & Insights
```

---

## 🧠 NLP Preprocessing Steps

| Step | Function | What it does |
|------|----------|-------------|
| 1 | `remove_urls()` | Removes http links and emails |
| 2 | `remove_emojis()` | Strips non-ASCII / emoji characters |
| 3 | `to_lowercase()` | Converts all text to lowercase |
| 4 | `handle_repeated_chars()` | `sooooo → so` |
| 5 | `remove_punctuation()` | Removes `!`, `?`, `.` etc. |
| 6 | `remove_numbers()` | Removes standalone digits |
| 7 | `tokenize()` | Splits text into word tokens |
| 8 | `remove_stopwords()` | Removes common words (keeps `not`, `no`) |
| 9 | `remove_short_tokens()` | Removes tokens of length ≤ 2 |
| 10 | `lemmatize_tokens()` | Returns real dictionary base forms |

---

## ⚙️ Feature Engineering

| Method | Description | Sparsity | Context |
|--------|-------------|----------|---------|
| **Bag of Words** | Word count vectors | High | None |
| **TF-IDF** | Weighted by rarity | High | None |

Both use `ngram_range=(1, 2)` to capture bigrams like *"not good"* and *"highly recommended"*.

---

## 🤖 Models Trained

| Model | Type | Key Hyperparameters |
|-------|------|-------------------|
| Logistic Regression | Linear | `max_iter=1000` |
| Naive Bayes | Probabilistic | `alpha=1.0` |
| Decision Tree | Tree-based | `max_depth=10` |
| Random Forest | Ensemble | `n_estimators=100` |

---

## 📊 Results Summary

| Rank | Model | Vectorizer | Accuracy | F1 Score |
|------|-------|-----------|----------|----------|
| 🥇 1 | Logistic Regression | TF-IDF | 0.80 | 0.79 |
| 🥈 2 | Naive Bayes | TF-IDF | 0.70 | 0.69 |
| 🥉 3 | Random Forest | TF-IDF | 0.70 | 0.69 |
| 4 | Logistic Regression | BoW | 0.70 | 0.69 |
| 5 | Decision Tree | Both | 0.50 | 0.49 |

> ✅ **Best Model: TF-IDF + Logistic Regression**

---

## 📈 Evaluation Metrics Used

- **Accuracy** — Overall correct predictions
- **Precision** — How many predicted positives were actually positive
- **Recall** — How many actual positives were correctly identified
- **F1 Score** — Harmonic mean of Precision and Recall (main metric)
- **Confusion Matrix** — Visual breakdown of predictions per class

---

## 💡 Key Findings

**Best Preprocessing:**
- Keeping negation words (`not`, `no`) is critical — removing them flips sentiment
- Lemmatization outperforms stemming — always returns real words
- Bigrams capture meaningful phrases that single words miss

**Best Vectorizer:** TF-IDF — rewards rare informative words, penalizes common ones

**Best Model:** Logistic Regression — fast, interpretable, handles sparse high-dimensional data well

**Key Takeaway:**
> Preprocessing quality matters more than model complexity. A well-cleaned dataset with a simple model outperforms a noisy dataset with a complex model every time.

---

## 🚀 How to Run

### Google Colab (Recommended)
1. Open [colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload notebook**
3. Select `sentiment_analysis_final.ipynb`
4. Click **Runtime → Run all**

### Jupyter Notebook (Local)
```bash
pip install nltk scikit-learn pandas numpy matplotlib seaborn
jupyter notebook sentiment_analysis_final.ipynb
```
Then click **Kernel → Restart & Run All**

---

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `nltk` | Tokenization, stopwords, lemmatization |
| `scikit-learn` | Vectorizers, ML models, evaluation metrics |
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting charts |
| `seaborn` | Heatmaps and styled visualizations |

All dependencies are auto-installed in the first notebook cell.

---

## 👤 Author

**Sannidhya Bahulekar**  
Data Science Intern – February 2026  
[GitHub Profile](https://github.com/sannidhya-b)
