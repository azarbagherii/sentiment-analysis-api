from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """Sentiment analysis using Hugging Face transformers."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        """
        Initialize sentiment analyzer.
        
        Args:
            model_name: Hugging Face model identifier
        """
        self.model_name = model_name
        self.device = 0 if torch.cuda.is_available() else -1
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
    def load_model(self):
        """Load the model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            
            # Create pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                return_all_scores=True
            )
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def analyze(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Analyze sentiment of text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Tuple of (sentiment_label, confidence, all_scores)
        """
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Get predictions
        results = self.pipeline(text)[0]
        
        # Extract scores
        scores = {item['label']: round(item['score'], 4) for item in results}
        
        # Get top prediction
        top_prediction = max(results, key=lambda x: x['score'])
        sentiment = top_prediction['label']
        confidence = round(top_prediction['score'], 4)
        
        return sentiment, confidence, scores
    
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.pipeline is not None