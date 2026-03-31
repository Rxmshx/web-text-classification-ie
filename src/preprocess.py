import re
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

def _download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
         nltk.data.find('tokenizers/punkt')
    except LookupError:
         nltk.download('punkt')
    try:
         nltk.data.find('corpora/wordnet')
    except LookupError:
         nltk.download('wordnet')

_download_nltk_data()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_html(text):
    """Removes HTML tags from a text."""
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

def preprocess_text(text):
    """
    Cleans, tokenizes, removes stopwords, and lemmatizes the text using NLTK.
    """
    if not text:
        return ""
    
    # 1. Clean HTML
    text = clean_html(text)
    
    # 2. Lowercase and Basic cleaning
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = text.lower().strip()
    
    # Process with NLTK
    tokens = word_tokenize(text)
    
    # 3. Lemmatization & Stopword Removal
    cleaned_tokens = []
    for token in tokens:
        if token not in stop_words and len(token) > 2:
             cleaned_tokens.append(lemmatizer.lemmatize(token))
             
    return " ".join(cleaned_tokens)

if __name__ == '__main__':
    sample = "<html><body><p>Apple is looking at buying U.K. startup for $1 billion!</p></body></html>"
    print("Original:", sample)
    print("Preprocessed:", preprocess_text(sample))
