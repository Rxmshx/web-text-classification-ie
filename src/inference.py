import os
import joblib
from textblob import TextBlob
from rake_nltk import Rake

# Import sub-modules (using relative or absolute imports based on execution)
try:
    from .preprocess import preprocess_text
    from .ner_extraction import extract_entities
except ImportError:
    from preprocess import preprocess_text
    from ner_extraction import extract_entities

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'classifier.pkl')
VEC_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

model = None
vectorizer = None

def load_classifier():
    global model, vectorizer
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        raise Exception("Model or Vectorizer not found. Please run src/train_model.py first.")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)

def extract_keywords(text):
    """
    Uses RAKE (Rapid Automatic Keyword Extraction) to find keywords.
    """
    try:
        r = Rake()
        r.extract_keywords_from_text(text)
        # return top 5 keywords
        return r.get_ranked_phrases()[:5]
    except Exception as e:
        print("RAKE keyword extraction failed:", e)
        return []

def extract_sentiment(text):
    """
    Returns sentiment polarity (-1.0 to 1.0) and subjectivty using TextBlob.
    """
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    if polarity > 0.1:
        sentiment = 'Positive'
    elif polarity < -0.1:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    return {
        "polarity": round(polarity, 2),
        "sentiment": sentiment
    }

def analyze_text(text):
    """
    End-to-end pipeline:
    1. Preprocess
    2. Classify Category
    3. Extract Entities
    4. Extract Keywords
    5. Extract Sentiment
    """
    if model is None or vectorizer is None:
        load_classifier()
        
    # Preprocess
    clean_text = preprocess_text(text)
    
    # Predict Category
    vec = vectorizer.transform([clean_text])
    pred_category = model.predict(vec)[0]
    
    # Entities
    entities = extract_entities(text) # we pass raw text to spacy NER
    
    # Keywords
    keywords = extract_keywords(text)
    
    # Sentiment
    sentiment_info = extract_sentiment(text)
    
    return {
        "category": pred_category,
        "entities": entities,
        "keywords": keywords,
        "sentiment": sentiment_info
    }

if __name__ == '__main__':
    load_classifier()
    res = analyze_text("Apple has announced the new iPhone in California, which will cost $999. It is the best phone ever made!")
    import json
    print(json.dumps(res, indent=2))
