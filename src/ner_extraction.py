import nltk
import re

def _download_nltk_data():
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger_eng')
    except LookupError:
        nltk.download('averaged_perceptron_tagger_eng')
    try:
        nltk.data.find('chunkers/maxent_ne_chunker_tab')
    except LookupError:
        nltk.download('maxent_ne_chunker_tab')
    try:
        nltk.data.find('corpora/words')
    except LookupError:
        nltk.download('words')

_download_nltk_data()

def extract_entities(text):
    """
    Extracts structured entities using NLTK.
    Focuses on PERSON, ORG, GPE, MONEY, DATE.
    Since NLTK's built-in chunker uses slightly different tags (e.g. ORGANIZATION instead of ORG),
    we map them appropriately.
    """
    if not text:
        return {}
        
    entities = {
        'PERSON': set(),
        'ORG': set(),
        'GPE': set(),
        'MONEY': set(),
        'DATE': set()
    }
    
    # Tokenize and part-of-speech tagging
    tokens = nltk.word_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)
    
    # NLTK chunking for named entities
    try:
        chunks = nltk.ne_chunk(pos_tags, binary=False)
        for chunk in chunks:
            if hasattr(chunk, 'label'):
                entity_name = ' '.join(c[0] for c in chunk)
                label = chunk.label()
                
                if label == 'PERSON':
                    entities['PERSON'].add(entity_name)
                elif label in ['ORGANIZATION', 'ORG']:
                    entities['ORG'].add(entity_name)
                elif label in ['GPE', 'LOCATION', 'FACILITY']:
                    entities['GPE'].add(entity_name)
    except Exception as e:
        print("Entity chunking failed:", e)
        
    # NLTK isn't great at MONEY or DATE out of the box, so we add simple regex as a fallback backup
    money_pattern = r'\$[\d,]+(?:\.\d{2})?(?:\s(?:billion|million|trillion|B|M|K))?'
    date_pattern = r'(?:\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4}\b)|(?:\b\d{4}\b)'
    
    money_matches = re.findall(money_pattern, text)
    date_matches = re.findall(date_pattern, text)
    
    for m in money_matches:
        entities['MONEY'].add(m)
        
    for d in date_matches:
        # Avoid treating purely standalone numbers as years unless they really look like years, 
        # but for simplicity we will accept 4 digit numbers that fit common year contexts.
        if d.isdigit() and (int(d) < 1900 or int(d) > 2100):
            continue
        entities['DATE'].add(d)
        
    # Convert sets to lists for JSON serialization
    for key in entities:
        entities[key] = list(entities[key])
        
    return entities

if __name__ == '__main__':
    sample = "In 2023, Elon Musk announced that Tesla will invest $5 billion to build a factory in Berlin."
    print("Entities:", extract_entities(sample))
