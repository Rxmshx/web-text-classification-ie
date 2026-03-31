# Web Text Classification and Information Extraction System

An end-to-end Python system designed to scrape news articles, classify them into 5 categories (Politics, Business, Technology, Sports, Entertainment), extract keywords, analyze sentiment, and perform Named Entity Recognition (NER), all accessible via a modern Flask web interface.

## Project Structure

```text
nlp/
├── app.py                # Main Flask web server
├── requirements.txt      # Dependencies
├── README.md             # This file
├── data/                 # Raw/Preprocessed data including SQLite DB
├── models/               # Serialized scikit-learn model and vectorizer
├── src/                  # Core Python Modules
│   ├── scraper.py        # Web scraping logic
│   ├── preprocess.py     # Text cleaning using spaCy
│   ├── train_model.py    # TF-IDF + LogisticRegression model training
│   ├── inference.py      # Main inference pipeline wrapper
│   └── ner_extraction.py # Named Entity Recognition with spaCy
├── static/               # CSS styling
│   └── css/
│       └── style.css     # Premium UI styling
└── templates/            # HTML
    └── index.html        # Main web interface
```

## Setup Instructions

### 1. Install Dependencies
Ensure you have Python 3 installed. Then, run:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Download NLTK requirements for Keyword Extraction
We use RAKE which requires stop words and punkt from NLTK.
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab');"
```

### 3. Train the Initial Model
Before running the web app, you need a trained text classification model. Run the training script.
It will create synthetic training data, train a simple Logistic Regression model, and evaluate its performance.
```bash
python src/train_model.py
```

### 4. Run the Web Application
Start the Flask server:
```bash
python app.py
```

Open a web browser and go to: `http://127.0.0.1:5000`

### Usage
- Paste a URL to a news article (e.g. from BBC News) or raw text.
- The system will fetch the text and provide the Predicted Category, Keywords, Entities, and Sentiment.
