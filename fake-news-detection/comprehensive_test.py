import pickle

print("=" * 70)
print("FAKE NEWS DETECTION - COMPREHENSIVE TEST")
print("=" * 70)

# Load model
with open('models/fake_news_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Test cases
test_cases = [
    ("REAL", "The Federal Reserve announced a 0.25% interest rate increase following today's meeting to address inflation concerns."),
    ("REAL", "Scientists at MIT published peer-reviewed research on renewable energy efficiency in the journal Nature Energy."),
    ("REAL", "The World Health Organization released new guidelines for vaccine distribution in developing countries."),
    ("FAKE", "BREAKING: Government CONFIRMS aliens living among us, mainstream media REFUSES to report the TRUTH!!!"),
    ("FAKE", "SHOCKING: 5G towers proven to cause cancer, doctors SILENCED by big pharma conspiracy!!!"),
    ("FAKE", "You won't BELIEVE what this celebrity did, click here now before it's DELETED forever!!!"),
    ("FAKE", "EXCLUSIVE: Secret documents reveal politicians are LIZARD PEOPLE, wake up sheeple!!!"),
    ("REAL", "The Department of Education announced new funding for public schools in rural areas starting next fiscal year."),
]

print("\nTesting {} news articles...\n".format(len(test_cases)))

correct = 0
for expected, text in test_cases:
    pred = model.predict([text.lower()])[0]
    prob = model.predict_proba([text.lower()])[0]
    label = "REAL" if pred == 1 else "FAKE"
    confidence = max(prob) * 100
    
    is_correct = (label == expected)
    correct += is_correct
    status = "[CORRECT]" if is_correct else "[WRONG]"
    
    print(f"{status} Expected: {expected} | Predicted: {label} ({confidence:.1f}%)")
    print(f"   Text: {text[:80]}...")
    print()

print("=" * 70)
print(f"ACCURACY: {correct}/{len(test_cases)} ({correct/len(test_cases)*100:.1f}%)")
print("=" * 70)
