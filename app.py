from flask import Flask, render_template, request, jsonify
import sqlite3
import os
import json
from src.scraper import universal_scrape
from src.inference import analyze_text, load_classifier

app = Flask(__name__)
DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'predictions.db')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_type TEXT,
            input_content TEXT,
            headline TEXT,
            category TEXT,
            sentiment TEXT,
            keywords TEXT,
            entities TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_to_db(input_type, content, headline, results):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO requests (input_type, input_content, headline, category, sentiment, keywords, entities)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            input_type,
            content,
            headline,
            results.get("category"),
            results.get("sentiment", {}).get("sentiment"),
            json.dumps(results.get("keywords", [])),
            json.dumps(results.get("entities", {}))
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving to db: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    input_text = data.get('text', '').strip()
    input_type = data.get('type', 'text') # 'url' or 'text'
    
    if not input_text:
        return jsonify({"error": "No input provided"}), 400
        
    headline = "Manual Text Input"
    content_to_analyze = input_text
    
    if input_type == 'url':
        scraped_data = universal_scrape(input_text)
        if not scraped_data or "error" in scraped_data:
            return jsonify({"error": "Failed to scrape URL"}), 400
        content_to_analyze = scraped_data.get('content')
        headline = scraped_data.get('headline', headline)
        if not content_to_analyze:
             return jsonify({"error": "No text content found at URL"}), 400
    
    try:
        # Load the classifier dynamically (if not loaded)
        load_classifier()
        results = analyze_text(content_to_analyze)
        
        # Save analysis to database
        save_to_db(input_type, input_text, headline, results)
        
        return jsonify({
             "headline": headline,
             "results": results,
             "preview": content_to_analyze[:300] + ("..." if len(content_to_analyze) > 300 else "")
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    init_db()
    # check model
    try:
         load_classifier()
         print("Pre-trained text classification model matched and loaded.")
    except Exception as e:
         print(f"[{e}] You must run 'python src/train_model.py' to generate the model first.")
    
    app.run(debug=True, port=5000)
