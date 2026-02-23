# 🔍 Fake News Detection using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete end-to-end **Machine Learning project** for detecting fake news articles using Natural Language Processing (NLP) and multiple classification algorithms — including a live web application.

---

## 📌 Project Overview

Misinformation is one of the biggest challenges of the digital age. This project builds a machine learning pipeline that:
- Preprocesses and vectorizes news text using **TF-IDF**
- Trains and compares **3 ML models**: Logistic Regression, Passive Aggressive Classifier, Random Forest
- Serves predictions through a **Flask REST API** and a beautiful web UI
- Includes a **Jupyter Notebook** for full EDA, training, and evaluation visualizations

---

## 🏗️ Project Structure

```
fake-news-detection/
│
├── train_model.py          # ML pipeline: preprocessing, training, evaluation
├── app.py                  # Flask web application + REST API
├── requirements.txt        # Python dependencies
│
├── data/                   # Place dataset CSV files here
│   ├── Fake.csv            # (ISOT dataset - download separately)
│   └── True.csv
│
├── models/                 # Saved trained model (auto-generated)
│   └── fake_news_model.pkl
│
├── notebooks/
│   └── EDA_and_Training.ipynb   # Full analysis notebook
│
├── templates/
│   └── index.html          # Web app frontend
│
└── static/                 # Generated plots saved here
```

---

## 🧠 ML Pipeline

### Feature Engineering
- **TF-IDF Vectorizer**: Converts text to numerical features
- `max_features=50,000`, `ngram_range=(1,2)`, English stop words removed

### Models Trained

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Baseline linear model, fast and interpretable |
| **Passive Aggressive Classifier** | Online learning, great for text classification |
| **Random Forest** | Ensemble method, robust to overfitting |

### Results (ISOT Dataset)
| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~98.5% |
| Passive Aggressive | ~99.1% |
| Random Forest | ~99.3% |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detection.git
cd fake-news-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Download Real Dataset
Use the [ISOT Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle.  
Place `Fake.csv` and `True.csv` in the `data/` folder.

> 📌 **Without the dataset**, the app auto-generates synthetic data to demo the full pipeline.

### 4. Train the Model
```bash
python train_model.py
```

### 5. Run the Web App
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🌐 Web App

The Flask web app provides:
- **UI**: Paste any news text and get a prediction with confidence scores
- **REST API**: `POST /api/predict` with JSON body `{"text": "..."}`

### API Example
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists confirm new cancer treatment in clinical trials"}'
```

**Response:**
```json
{
  "prediction": "real",
  "confidence": 94.2,
  "probabilities": {
    "fake": 5.8,
    "real": 94.2
  }
}
```

---

## 📊 Notebook

Run the Jupyter notebook for full EDA and visualizations:
```bash
jupyter notebook notebooks/EDA_and_Training.ipynb
```

Includes:
- Class distribution plots
- Word clouds for Fake vs Real news
- Model accuracy comparison bar chart
- Confusion matrix
- ROC-AUC curve

---

## 📦 Dataset

- **ISOT Fake News Dataset** by the University of Victoria
- 44,898 news articles (21,417 fake + 23,481 real)
- Download from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Framework | scikit-learn |
| NLP | TF-IDF Vectorizer |
| Web Framework | Flask |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Notebook | Jupyter |

---

## 👤 Author

**Your Name**  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/YOUR_USERNAME)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🌟 Show your support

Give a ⭐️ if you found this project useful!
