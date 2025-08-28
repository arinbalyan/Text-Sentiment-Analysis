"""
Sentiment Analysis Engine Module

This module provides two lightweight sentiment analysis engines:
1. NLTK VADER (rule-based, optimized for social media)
2. TextBlob (lexicon + Naïve Bayes, simpler approach)

Both engines are pre-built and require no training data.
"""

import string
import re
from typing import Dict, Tuple, Union
from enum import Enum


class SentimentEngine(Enum):
    """Available sentiment analysis engines."""
    VADER = "vader"
    TEXTBLOB = "textblob"


class SentimentResult:
    """Container for sentiment analysis results."""

    def __init__(self, engine: SentimentEngine, sentiment: str,
                 confidence: float, raw_scores: Dict[str, float]):
        self.engine = engine
        self.sentiment = sentiment  # "positive", "negative", "neutral"
        self.confidence = confidence
        self.raw_scores = raw_scores
        self.emoji = self._get_emoji()

    def _get_emoji(self) -> str:
        """Get appropriate emoji for sentiment."""
        if self.sentiment == "positive":
            return "😃"
        elif self.sentiment == "negative":
            return "😞"
        else:
            return "😐"

    def get_display_color(self) -> str:
        """Get Streamlit color for sentiment."""
        if self.sentiment == "positive":
            return "green"
        elif self.sentiment == "negative":
            return "red"
        else:
            return "gray"

    def __str__(self) -> str:
        return ".2f"


class SentimentEngineManager:
    """Manages both VADER and TextBlob sentiment analysis engines."""

    def __init__(self):
        self.vader = None
        self._initialize_engines()

    def _initialize_engines(self):
        """Initialize sentiment analysis engines."""
        try:
            # Initialize NLTK VADER
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            # Ensure VADER lexicon is available
            try:
                nltk.data.find('vader_lexicon')
            except LookupError:
                nltk.download('vader_lexicon', quiet=True)

            self.vader = SentimentIntensityAnalyzer()
        except ImportError:
            self.vader = None
            print("Warning: NLTK not available. VADER engine will be disabled.")
        except Exception as e:
            self.vader = None
            print(f"Warning: Error initializing VADER: {e}")

    def preprocess_text(self, text: str) -> str:
        """Basic text preprocessing."""
        if not text:
            return ""

        # Remove excessive whitespace and newlines
        text = re.sub(r'\s+', ' ', text.strip())

        # Remove extra punctuation at the end
        text = re.sub(r'[.!?]{2,}$', '.', text)

        return text

    def analyze_vader(self, text: str) -> SentimentResult:
        """Analyze sentiment using NLTK VADER."""
        if self.vader is None:
            raise RuntimeError("VADER engine not available. Make sure NLTK is installed.")

        cleaned_text = self.preprocess_text(text)
        if not cleaned_text:
            return SentimentResult(
                SentimentEngine.VADER,
                "neutral",
                1.0,
                {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}
            )

        # Get polarity scores
        scores = self.vader.polarity_scores(cleaned_text)

        # Determine sentiment based on compound score
        compound = scores['compound']
        if compound >= 0.05:
            sentiment = "positive"
            confidence = compound
        elif compound <= -0.05:
            sentiment = "negative"
            confidence = abs(compound)
        else:
            sentiment = "neutral"
            confidence = max(1 - abs(compound), 0.5)  # At least 50% confidence for neutral

        # Normalize confidence to 0-1 range
        confidence = min(confidence, 1.0)

        return SentimentResult(
            SentimentEngine.VADER,
            sentiment,
            confidence,
            scores
        )

    def analyze_textblob(self, text: str) -> SentimentResult:
        """Analyze sentiment using TextBlob."""
        try:
            from textblob import TextBlob
        except ImportError:
            raise RuntimeError("TextBlob not available. Make sure textblob is installed.")

        cleaned_text = self.preprocess_text(text)
        if not cleaned_text:
            return SentimentResult(
                SentimentEngine.TEXTBLOB,
                "neutral",
                1.0,
                {"polarity": 0.0, "subjectivity": 0.0}
            )

        # Analyze sentiment
        blob = TextBlob(cleaned_text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Determine sentiment based on polarity (-1 to 1)
        if polarity > 0:
            sentiment = "positive"
            confidence = polarity  # Use polarity as confidence
        elif polarity < 0:
            sentiment = "negative"
            confidence = abs(polarity)  # Use absolute polarity as confidence
        else:
            sentiment = "neutral"
            confidence = 1.0  # Full confidence for neutral

        return SentimentResult(
            SentimentEngine.TEXTBLOB,
            sentiment,
            confidence,
            {"polarity": polarity, "subjectivity": subjectivity}
        )

    def analyze_sentiment(self, text: str, engine: SentimentEngine = SentimentEngine.VADER) -> SentimentResult:
        """Main method to analyze sentiment with specified engine."""
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if engine == SentimentEngine.VADER:
            if self.vader is None:
                # Fallback to TextBlob if VADER fails
                print("Warning: VADER not available, falling back to TextBlob")
                return self.analyze_textblob(text)
            return self.analyze_vader(text)
        elif engine == SentimentEngine.TEXTBLOB:
            return self.analyze_textblob(text)
        else:
            raise ValueError(f"Unsupported sentiment engine: {engine}")

    def get_available_engines(self) -> Dict[str, bool]:
        """Check which engines are available."""
        vader_available = self.vader is not None

        textblob_available = False
        try:
            import textblob
            textblob_available = True
        except ImportError:
            textblob_available = False

        return {
            "vader": vader_available,
            "textblob": textblob_available
        }


# Global instance
sentiment_manager = SentimentEngineManager()


# Convenience functions for easy use
def analyze_sentiment(text: str, engine: str = "vader") -> SentimentResult:
    """Convenience function to analyze sentiment."""
    if engine.lower() == "vader":
        return sentiment_manager.analyze_sentiment(text, SentimentEngine.VADER)
    elif engine.lower() == "textblob":
        return sentiment_manager.analyze_sentiment(text, SentimentEngine.TEXTBLOB)
    else:
        raise ValueError(f"Unsupported engine: {engine}")


def analyze_multiple_texts(texts: list, engine: str = "vader") -> list:
    """Analyze multiple texts and return results."""
    return [analyze_sentiment(text, engine) for text in texts]