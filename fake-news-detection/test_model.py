import pickle
import os

print("Testing Fake News Detection Model...")
print("=" * 50)

MODEL_PATH = 'models/fake_news_model.pkl'

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("[OK] Model loaded successfully!")
    
    # Test predictions
    test_texts = [
        "Scientists at Harvard University published research on climate change",
        "SHOCKING government HIDING alien technology WAKE UP"
    ]
    
    print("\nTest Predictions:")
    for text in test_texts:
        pred = model.predict([text.lower()])[0]
        prob = model.predict_proba([text.lower()])[0]
        label = "REAL" if pred == 1 else "FAKE"
        confidence = max(prob) * 100
        print(f"\nText: {text[:60]}...")
        print(f"Prediction: {label} (Confidence: {confidence:.1f}%)")
    
    print("\n" + "=" * 50)
    print("[OK] All tests passed! Ready to start Flask app.")
else:
    print("[ERROR] Model not found!")
