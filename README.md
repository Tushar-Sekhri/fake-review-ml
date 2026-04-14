# 🔍 Fake Review Detector

A machine learning web app that predicts whether a product/restaurant review is **fake or genuine** using Natural Language Processing.

Built with **Streamlit**, **scikit-learn**, and **TF-IDF** vectorization.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e?logo=scikit-learn&logoColor=white)

---

## 🚀 Demo

Paste any review into the text box and click **Analyze Review** to get a prediction with confidence score.

---

## 📁 Project Structure

```
fake-review-ml/
├── app.py                 # Streamlit web app
├── requirements.txt       # Python dependencies
├── model/
│   ├── fake_review_model.pkl   # Trained Logistic Regression model
│   ├── vectorizer.pkl          # Fitted TF-IDF vectorizer
│   └── scaler.pkl              # Fitted StandardScaler
├── data/                       # Dataset (not included — too large)
└── notebooks/
    └── eda_and_training.ipynb  # EDA + model training notebook
```

---

## ⚙️ How It Works

1. **Text Cleaning** — Lowercased, punctuation & numbers removed, stop words filtered
2. **TF-IDF Vectorization** — Converts text to 8,000-dimensional feature vectors (unigrams + bigrams)
3. **Feature Engineering** — Review length is scaled and appended
4. **Prediction** — Logistic Regression classifies the review as Fake or Real

---

## 📊 Model Performance

| Model               | Accuracy |
|----------------------|----------|
| **Logistic Regression** | **73.5%** |
| SVM (LinearSVC)      | 71.9%    |
| Random Forest        | 71.6%    |

> **Note:** Labels are approximated using extreme star ratings (1★ & 5★ = fake). This is a proxy — not ground-truth labels — so real-world accuracy may differ.

---

## 🛠️ Setup & Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/fake-review-ml.git
cd fake-review-ml

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

> **Dataset:** The Yelp review dataset (~5 GB) is not included. Download it from the [Yelp Open Dataset](https://www.yelp.com/dataset) and place `yelp_academic_dataset_review.json` in the `data/` folder if you want to retrain.

---

## 📓 Notebook

The full EDA and training process is in [`notebooks/eda_and_training.ipynb`](notebooks/eda_and_training.ipynb), including:
- Data exploration & visualizations
- Text preprocessing pipeline
- Model comparison (Logistic Regression vs SVM vs Random Forest)
- Confusion matrix & classification report

---

## 🧰 Tech Stack

- **Python 3.10+**
- **Streamlit** — Web UI
- **scikit-learn** — ML model & TF-IDF
- **pandas / numpy / scipy** — Data processing

---

## 📄 License

This project is for educational/portfolio purposes.
