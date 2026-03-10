from transformers import pipeline
import pandas as pd
import numpy as np
from typing import Dict, List, Union
import joblib
import os

class SentimentAnalyzer:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        """
        Initialize with a pre-trained Hugging Face model.
        Default: DistilBERT fine-tuned on SST-2 (sentiment analysis).
        """
        print(f"Loading model: {model_name}")
        self.classifier = pipeline("sentiment-analysis", model=model_name)
        self.model_name = model_name
        
        # Label mapping for consistency
        self.label_map = {
            'POSITIVE': 'Positive',
            'NEGATIVE': 'Negative',
            'NEUTRAL': 'Neutral',
            'LABEL_0': 'Negative',
            'LABEL_1': 'Positive',
            'LABEL_2': 'Neutral'
        }
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment of a single text.
        Returns: dict with label, score, and confidence.
        """
        if not text or not isinstance(text, str):
            return {
                'text': text,
                'sentiment': 'Error',
                'confidence': 0.0,
                'score': 0.0
            }
        
        # Truncate long text (BERT has 512 token limit)
        text = text[:1000]
        
        try:
            result = self.classifier(text)[0]
            
            # Normalize label
            raw_label = result['label'].upper()
            sentiment = self.label_map.get(raw_label, raw_label.title())
            
            # Calculate score (-1 to 1 scale)
            confidence = result['score']
            score = confidence if sentiment == 'Positive' else -confidence if sentiment == 'Negative' else 0
            
            return {
                'text': text[:100] + "..." if len(text) > 100 else text,
                'sentiment': sentiment,
                'confidence': round(confidence * 100, 2),  # Percentage
                'score': round(score, 3),
                'raw_result': result
            }
            
        except Exception as e:
            return {
                'text': text[:100],
                'sentiment': 'Error',
                'confidence': 0.0,
                'score': 0.0,
                'error': str(e)
            }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """
        Analyze sentiment for multiple texts.
        """
        results = []
        for i, text in enumerate(texts):
            if i % 10 == 0:
                print(f"Processing {i+1}/{len(texts)}...")
            result = self.analyze(text)
            result['id'] = i
            results.append(result)
        return results
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Analyze all texts in a DataFrame column.
        """
        texts = df[text_column].fillna("").tolist()
        results = self.analyze_batch(texts)
        
        # Add results to DataFrame
        df['sentiment'] = [r['sentiment'] for r in results]
        df['confidence'] = [r['confidence'] for r in results]
        df['sentiment_score'] = [r['score'] for r in results]
        
        return df
    
    def get_sentiment_distribution(self, texts: List[str]) -> Dict:
        """
        Get overall statistics for a list of texts.
        """
        results = self.analyze_batch(texts)
        
        sentiments = [r['sentiment'] for r in results if r['sentiment'] != 'Error']
        total = len(sentiments)
        
        if total == 0:
            return {'error': 'No valid sentiments analyzed'}
        
        distribution = {
            'Positive': sentiments.count('Positive') / total * 100,
            'Negative': sentiments.count('Negative') / total * 100,
            'Neutral': sentiments.count('Neutral') / total * 100
        }
        
        avg_confidence = np.mean([r['confidence'] for r in results if r['sentiment'] != 'Error'])
        
        return {
            'total_analyzed': total,
            'sentiment_distribution': {k: round(v, 2) for k, v in distribution.items()},
            'average_confidence': round(avg_confidence, 2),
            'dominant_sentiment': max(distribution, key=distribution.get)
        }

if __name__ == "__main__":
    # Test the analyzer
    analyzer = SentimentAnalyzer()
    
    test_texts = [
        "I love this product! It's amazing and works perfectly.",
        "Terrible experience. Complete waste of money.",
        "It's okay, nothing special but does the job.",
        "Best purchase I've ever made! Highly recommend.",
        "Disappointed with the quality. Broke after one week."
    ]
    
    print("\\n=== Single Text Analysis ===")
    for text in test_texts[:2]:
        result = analyzer.analyze(text)
        print(f"\\nText: {text}")
        print(f"Sentiment: {result['sentiment']} ({result['confidence']}%)")
    
    print("\\n=== Batch Analysis ===")
    results = analyzer.analyze_batch(test_texts)
    for r in results:
        print(f"{r['sentiment']:10} | {r['confidence']:5.1f}% | {r['text'][:50]}...")
    
    print("\\n=== Distribution Stats ===")
    stats = analyzer.get_sentiment_distribution(test_texts)
    print(stats)
