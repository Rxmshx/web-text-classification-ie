import os
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Extended Synthetic Data for training 5 categories: Politics, Business, Technology, Sports, Entertainment
DUMMY_DATA = {
    "Technology": [
        "Apple announces new iPhone with revolutionary AI features and amazing battery life.",
        "Microsoft acquires a new gaming studio for 5 billion dollars to expand xbox game pass.",
        "Google releases new update to Android OS focusing on privacy and security.",
        "OpenAI launches new GPT-5 model with advanced reasoning capabilities.",
        "The latest silicon chip from TSMC promises 30% faster processing and lower power."
    ],
    "Sports": [
        "Real Madrid wins the Champions League title after a thrilling final against Liverpool.",
        "LeBron James scores 40 points in the Lakers overtime victory against the Warriors.",
        "Tiger Woods makes a stunning comeback at the Masters tournament.",
        "Max Verstappen secures pole position at the Monaco Grand Prix.",
        "The Olympic games opening ceremony dazzled millions of viewers worldwide."
    ],
    "Politics": [
        "The senate passes the new infrastructure bill after months of intense debate.",
        "Prime Minister announces new cabinet reshuffle ahead of the upcoming elections.",
        "G7 summit concludes with leaders agreeing on historic climate action goals.",
        "The mayor of New York signs a new executive order regarding public housing.",
        "Diplomatic talks between the two nations stall over trade disagreements."
    ],
    "Business": [
        "Stock market reaches all-time high as tech stocks soar amid earnings reports.",
        "Inflation drops to lowest level in three years providing relief to consumers.",
        "Federal Reserve announces interest rate cuts to stimulate economic growth.",
        "Major retail chain files for bankruptcy after struggling to recover from pandemic losses.",
        "Oil prices jump following production cuts by OPEC members."
    ],
    "Entertainment": [
        "The newly released sci-fi movie breaks box office records in its opening weekend.",
        "Famous pop star wins Album of the Year at the Grammy Awards.",
        "Hollywood actors union reaches a tentative agreement to end the month-long strike.",
        "Popular streaming service announces the cancellation of fan-favorite show.",
        "The Oscars featured surprising snubs and unforgettable red carpet moments."
    ]
}

def load_data():
    """Generates X and Y from dummy data."""
    X = []
    y = []
    for label, texts in DUMMY_DATA.items():
        for text in texts:
            # We skip heavy spacy preprocessing here to keep it lightweight, 
            # though in production we should pass it through preprocess_text()
            X.append(text)
            y.append(label)
    return X, y

def train():
    print("Loading synthetic data...")
    X, y = load_data()
    
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Logistic Regression model...")
    model = LogisticRegression(random_state=42)
    model.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"\nAccuracy: {acc:.2f}")
    print("Classification Report:\n", report)
    
    # Save Model and Vectorizer
    model_path = os.path.join(MODEL_DIR, 'classifier.pkl')
    vec_path = os.path.join(MODEL_DIR, 'vectorizer.pkl')
    
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"\nModel strictly saved to {model_path} and vectorizer to {vec_path}")

if __name__ == '__main__':
    train()
