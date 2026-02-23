"""
Fake News Detection - Model Training Script
Uses TF-IDF + Logistic Regression, Passive Aggressive Classifier, and Random Forest
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. Load and Preprocess Data
# ─────────────────────────────────────────────

def load_data(fake_path='data/Fake.csv', true_path='data/True.csv'):
    """Load ISOT Fake News dataset (or generate synthetic data for demo)."""
    if os.path.exists(fake_path) and os.path.exists(true_path):
        fake = pd.read_csv(fake_path)
        true = pd.read_csv(true_path)
        fake['label'] = 0   # 0 = Fake
        true['label'] = 1   # 1 = Real
        df = pd.concat([fake, true], ignore_index=True)
        df['text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    else:
        print("[INFO] Real dataset not found. Generating synthetic demo data...")
        df = generate_synthetic_data()

    df = df[['text', 'label']].dropna()
    df['text'] = df['text'].str.lower().str.replace(r'[^a-z\s]', '', regex=True)
    return df


def generate_synthetic_data(n=2000):
    """Generate synthetic fake/real news for demo purposes."""
    import random
    random.seed(42)

    fake_templates = [
        "BREAKING scientists CONFIRM {} causes {} government HIDING truth",
        "SHOCKING {} reveals {} conspiracy exposed millions at risk",
        "EXCLUSIVE leaked documents prove {} is secretly {}",
        "{} BANNED by elite establishment refuses to report {}",
        "You wont believe what {} did to {} mainstream media silent",
    ]
    real_templates = [
        "Researchers at {} university published a study on {} in the journal Nature",
        "The {} announced new policy regarding {} effective next quarter",
        "Scientists discover {} may influence {} according to peer reviewed research",
        "{} held a press conference addressing {} citing official data",
        "A report by {} details {} findings based on analysis",
    ]

    nouns = ["vaccines", "climate change", "5G towers", "politicians", "scientists",
             "the moon", "water supply", "food additives", "tech companies", "banks"]

    rows = []
    for _ in range(n // 2):
        t = random.choice(fake_templates).format(random.choice(nouns), random.choice(nouns))
        rows.append({'text': t, 'label': 0})
    for _ in range(n // 2):
        template = random.choice(real_templates)
        t = template.format(random.choice(nouns), random.choice(nouns))
        rows.append({'text': t, 'label': 1})

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 2. Train Models
# ─────────────────────────────────────────────

def train_and_evaluate(df):
    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words='english')),
            ('clf', LogisticRegression(max_iter=1000, C=1.0))
        ]),
        'Passive Aggressive': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words='english')),
            ('clf', PassiveAggressiveClassifier(max_iter=1000))
        ]),
        'Random Forest': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english')),
            ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
        ]),
    }

    best_model = None
    best_acc = 0
    results = {}

    for name, pipeline in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

        if acc > best_acc:
            best_acc = acc
            best_model = pipeline
            best_model_name = name

    print(f"\n[BEST] Best Model: {best_model_name} ({best_acc:.4f})")
    return best_model, results


# ─────────────────────────────────────────────
# 3. Save Model
# ─────────────────────────────────────────────

def save_model(model, path='models/fake_news_model.pkl'):
    os.makedirs('models', exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n[SAVED] Model saved to {path}")


def load_model(path='models/fake_news_model.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)


def predict(text, model):
    """Predict if a news article is Fake or Real."""
    text = text.lower()
    pred = model.predict([text])[0]
    prob = model.predict_proba([text])[0]
    label = "REAL" if pred == 1 else "FAKE"
    confidence = max(prob) * 100
    return label, confidence


# ─────────────────────────────────────────────
# 4. Main
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("Fake News Detection - Model Training")
    print("=" * 50)

    df = load_data()
    print(f"Dataset: {len(df)} articles | Fake: {(df.label==0).sum()} | Real: {(df.label==1).sum()}")

    model, results = train_and_evaluate(df)
    save_model(model)

    # Demo predictions
    print("\nSample Predictions:")
    samples = [
        "Scientists at Harvard University published findings on climate change effects.",
        "SHOCKING: Government HIDING alien technology from the public WAKE UP SHEEPLE",
        "The Federal Reserve announced interest rate changes at today's meeting.",
        "BREAKING: 5G towers proven to cause mind control, doctors SILENCED",
    ]
    for s in samples:
        label, conf = predict(s, model)
        print(f"\n  '{s[:60]}...'" if len(s) > 60 else f"\n  '{s}'")
        print(f"  → Prediction: {label} | Confidence: {conf:.1f}%")
