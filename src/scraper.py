import requests
from bs4 import BeautifulSoup
import re
from datetime import datetime

def scrape_bbc_news(url):
    """Scrapes headline and content from a BBC News article."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract Headline
        headline = ""
        h1 = soup.find('h1')
        if h1:
             headline = h1.get_text().strip()
        
        # Extract Content (BBC usually puts text in <p> with matching class prefixes or data-component)
        paragraphs = soup.find_all('p')
        content = " ".join([p.get_text().strip() for p in paragraphs if len(p.get_text()) > 20])
        
        # Extract Date (Often in time tags or metadata)
        date = ""
        time_tag = soup.find('time')
        if time_tag and time_tag.has_attr('datetime'):
             date = time_tag['datetime']
        
        return {
             "headline": headline,
             "content": content,
             "author": "BBC News",     # BBC often doesn't specify an author explicitly or hides it deeply
             "date": date,
             "source": "BBC News",
             "url": url
        }
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None

def scrape_yahoo_finance(url):
    """Scrapes headline and content from Yahoo Finance."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        headline = ""
        h1 = soup.find('h1')
        if h1:
             headline = h1.get_text().strip()
             
        paragraphs = soup.find_all('p')
        content = " ".join([p.get_text().strip() for p in paragraphs])
        
        return {
             "headline": headline,
             "content": content,
             "author": "Yahoo Finance",
             "date": datetime.now().strftime("%Y-%m-%d"),
             "source": "Yahoo Finance",
             "url": url
        }
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None

def universal_scrape(url):
    """Detects the domain and applies the relevant scraper, or defaults to a generic scraper."""
    if "bbc.com" in url or "bbc.co.uk" in url:
        return scrape_bbc_news(url)
    elif "finance.yahoo.com" in url:
        return scrape_yahoo_finance(url)
    else:
        # Generic scraper
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0'
            }
            response = requests.get(url, headers=headers, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            headline = soup.find('h1').get_text().strip() if soup.find('h1') else soup.title.string if soup.title else "No Title"
            content = " ".join([p.get_text().strip() for p in soup.find_all('p') if len(p.get_text()) > 20])
            return {
                "headline": headline,
                "content": content,
                "author": "Unknown",
                "date": datetime.now().strftime("%Y-%m-%d"),
                "source": "Generic",
                "url": url
            }
        except Exception as e:
             return {"error": str(e)}

if __name__ == '__main__':
    # Test the basic scraper
    sample_url = "https://www.bbc.com/news/world-us-canada-60000000"
    print(scrape_bbc_news(sample_url))
