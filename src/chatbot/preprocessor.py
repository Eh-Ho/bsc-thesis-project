import re
import pandas as pd
from hazm import Normalizer, WordTokenizer

class HazmPreprocessor:
    def __init__(self, stopwords_file_path):
        """Initialize the preprocessor with stopwords and compiled patterns."""
        self.stopwords = set(pd.read_fwf(stopwords_file_path, header=None)[0].tolist())
        self.punctuations_pattern = re.compile(r'[^\w\s]')
        self.unicode_pattern = re.compile(r'[\u200c\u200e]')
        self.normalizer = Normalizer()
        self.tokenizer = WordTokenizer()

    def remove_symbols_and_unicodes(self, text):
        """Remove punctuation and unwanted Unicode characters from text."""
        text = self.punctuations_pattern.sub('', text)
        text = self.unicode_pattern.sub(' ', text)
        return text

    def normalize_text(self, text):
        """Normalize text using Hazm normalizer."""
        text = self.remove_symbols_and_unicodes(text)
        normalized_text = self.normalizer.normalize(text)
        return normalized_text

    def tokenize_text(self, text):
        """Tokenize text and remove stopwords."""
        tokens = self.tokenizer.tokenize(text)
        tokens = [t for t in tokens if t not in self.stopwords]
        return tokens

    def preprocess_documents(self, documents):
        """Preprocess a list of documents."""
        for doc in tqdm(documents, desc='Preprocessing documents'):
            content = doc.get('Doc_Content', '')
            normalized_text = self.normalize_text(content)
            tokens = self.tokenize_text(normalized_text)
            doc['Doc_Content'] = normalized_text
            doc['Tokens'] = tokens
        return documents