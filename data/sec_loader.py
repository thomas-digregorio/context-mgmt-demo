
import os
import re
import requests
from bs4 import BeautifulSoup
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SECLoader:
    """
    Loader for SEC 10-K filings.
    Fetches HTML content from a URL, parses it, and extracts clean text.
    """
    def __init__(self, cache_dir="data"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        # Using a proper User-Agent as required by SEC.gov
        # Format: "Sample Company Name AdminContact@<sample company domain>.com"
        self.headers = {
            "User-Agent": "MyResearchProject contact@research.org"
        }

    def fetch_10k(self, url, filename="sec_corpus_10k.txt"):
        """
        Fetches the 10-K filing from the given URL and saves the extracted text.
        """
        filepath = os.path.join(self.cache_dir, filename)
        
        if os.path.exists(filepath):
            logger.info(f"File {filepath} already exists. Loading from cache.")
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()

        logger.info(f"Downloading 10-K from {url}...")
        try:
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            html_content = response.text
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to download 10-K: {e}")
            raise

        logger.info("Parsing HTML and extracting text...")
        text_content = self._extract_text_from_html(html_content)
        
        # Adding some basic cleaning to remove too much whitespace
        text_content = re.sub(r'\n\s*\n', '\n\n', text_content)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text_content)
        
        logger.info(f"Saved extracted text to {filepath} ({len(text_content)} chars).")
        return text_content

    def _extract_text_from_html(self, html_content):
        """
        Extracts visible text from HTML content using BeautifulSoup.
        Attempting to keep structure somewhat reasonable.
        """
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "head", "title", "meta", "[document]"]):
            script.extract()

        # Get text
        text = soup.get_text(separator='\n')
        
        # Break into lines and remove leading and trailing space on each
        lines = (line.strip() for line in text.splitlines())
        # Break multi-headlines into a line each
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        # Drop blank lines
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text

if __name__ == "__main__":
    # Test with Apple's 2023 10-K
    APPLE_10K_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"
    loader = SECLoader()
    text = loader.fetch_10k(APPLE_10K_URL)
    print(f"Extracted {len(text)} characters.")
    print(f"First 500 chars:\n{text[:500]}")
