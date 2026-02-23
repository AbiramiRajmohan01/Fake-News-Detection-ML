"""
Fake News Detection - Flask Web Application
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import pickle
import os
import sys

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'

# Load or train model on startup
MODEL_PATH = 'models/fake_news_model.pkl'

def get_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    else:
        print("[INFO] Model not found. Training now...")
        from train_model import load_data, train_and_evaluate, save_model
        df = load_data()
        model, _ = train_and_evaluate(df)
        save_model(model)
        return model

model = get_model()

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username and password:
            session['user'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('analyze'))
        flash('Invalid credentials', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        if username and email and password:
            session['user'] = username
            flash('Registration successful!', 'success')
            return redirect(url_for('analyze'))
        flash('Please fill all fields', 'error')
    return render_template('register.html')

@app.route('/analyze')
def analyze():
    return render_template('analyze.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text or len(text) < 20:
        return jsonify({'error': 'Please enter at least 20 characters of news text.'}), 400

    text_clean = text.lower()
    pred = model.predict([text_clean])[0]
    prob = model.predict_proba([text_clean])[0]
    confidence = round(max(prob) * 100, 2)

    result = {
        'label': 'REAL' if pred == 1 else 'FAKE',
        'confidence': confidence,
        'fake_prob': round(prob[0] * 100, 2),
        'real_prob': round(prob[1] * 100, 2),
    }
    return jsonify(result)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for external use."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Provide JSON with "text" field.'}), 400

    text = data['text'].strip()
    text_clean = text.lower()
    pred = model.predict([text_clean])[0]
    prob = model.predict_proba([text_clean])[0]

    return jsonify({
        'prediction': 'real' if pred == 1 else 'fake',
        'confidence': round(max(prob) * 100, 2),
        'probabilities': {
            'fake': round(prob[0] * 100, 2),
            'real': round(prob[1] * 100, 2)
        }
    })

if __name__ == '__main__':
    import webbrowser
    from threading import Timer
    
    def open_browser():
        webbrowser.open('http://127.0.0.1:5000')
    
    Timer(1.5, open_browser).start()
    app.run(debug=True, port=5000)
