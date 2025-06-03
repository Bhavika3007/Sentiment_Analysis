import pandas as pd
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import re

class SentimentAnalyzer:
    """Performs sentiment analysis using VADER sentiment analyzer."""
    
    def __init__(self):
        self._download_vader_lexicon()
        self.analyzer = SentimentIntensityAnalyzer()
    
    def _download_vader_lexicon(self):
        """Download VADER lexicon if not already available."""
        try:
            nltk.data.find('vader_lexicon')
        except LookupError:
            nltk.download('vader_lexicon', quiet=True)
    
    def analyze_sentiment(self, df, text_column):
        """
        Perform sentiment analysis on the specified text column.
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of the column containing text
            
        Returns:
            pd.DataFrame: Dataframe with sentiment scores and labels
        """
        # Create a copy of the dataframe
        result_df = df.copy()
        
        # Clean and prepare text for analysis
        result_df[text_column] = result_df[text_column].astype(str)
        result_df['cleaned_text'] = result_df[text_column].apply(self._preprocess_text)
        
        # Calculate sentiment scores
        sentiment_scores = result_df['cleaned_text'].apply(self._get_sentiment_scores)
        
        # Extract individual scores
        result_df['compound_score'] = sentiment_scores.apply(lambda x: x['compound'])
        result_df['positive'] = sentiment_scores.apply(lambda x: x['pos'])
        result_df['neutral'] = sentiment_scores.apply(lambda x: x['neu'])
        result_df['negative'] = sentiment_scores.apply(lambda x: x['neg'])
        
        # Create sentiment labels
        result_df['sentiment_label'] = result_df['compound_score'].apply(self._classify_sentiment)
        
        # Add confidence score
        result_df['confidence'] = result_df.apply(self._calculate_confidence, axis=1)
        
        return result_df
    
    def _preprocess_text(self, text):
        """
        Preprocess text for sentiment analysis.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Handle emoticons and emojis (VADER handles these well, so keep them)
        # Just ensure we don't have corrupted characters
        text = text.encode('ascii', 'ignore').decode('ascii')
        
        return text
    
    def _get_sentiment_scores(self, text):
        """
        Get VADER sentiment scores for text.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Dictionary with sentiment scores
        """
        if not text or text.strip() == '':
            return {'compound': 0.0, 'pos': 0.0, 'neu': 1.0, 'neg': 0.0}
        
        try:
            scores = self.analyzer.polarity_scores(text)
            return scores
        except Exception as e:
            # Return neutral scores if analysis fails
            return {'compound': 0.0, 'pos': 0.0, 'neu': 1.0, 'neg': 0.0}
    
    def _classify_sentiment(self, compound_score):
        """
        Classify sentiment based on compound score.
        
        Args:
            compound_score (float): VADER compound score
            
        Returns:
            str: Sentiment label
        """
        if compound_score >= 0.05:
            return 'Positive'
        elif compound_score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'
    
    def _calculate_confidence(self, row):
        """
        Calculate confidence score for sentiment classification.
        
        Args:
            row (pd.Series): Row containing sentiment scores
            
        Returns:
            float: Confidence score
        """
        compound = abs(row['compound_score'])
        max_individual = max(row['positive'], row['neutral'], row['negative'])
        
        # Confidence is based on both compound score magnitude and dominance of individual scores
        confidence = (compound + max_individual) / 2
        
        return min(confidence, 1.0)  # Cap at 1.0
    
    def get_sentiment_summary(self, df):
        """
        Get summary statistics for sentiment analysis results.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            
        Returns:
            dict: Summary statistics
        """
        summary = {
            'total_posts': len(df),
            'positive_count': len(df[df['sentiment_label'] == 'Positive']),
            'neutral_count': len(df[df['sentiment_label'] == 'Neutral']),
            'negative_count': len(df[df['sentiment_label'] == 'Negative']),
            'average_compound_score': df['compound_score'].mean(),
            'most_positive_score': df['compound_score'].max(),
            'most_negative_score': df['compound_score'].min(),
            'average_confidence': df['confidence'].mean()
        }
        
        # Calculate percentages
        summary['positive_percentage'] = (summary['positive_count'] / summary['total_posts']) * 100
        summary['neutral_percentage'] = (summary['neutral_count'] / summary['total_posts']) * 100
        summary['negative_percentage'] = (summary['negative_count'] / summary['total_posts']) * 100
        
        return summary
    
    def extract_key_phrases(self, df, text_column, sentiment_type='all', top_n=10):
        """
        Extract key phrases from posts of specific sentiment.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            text_column (str): Name of text column
            sentiment_type (str): 'positive', 'negative', 'neutral', or 'all'
            top_n (int): Number of top phrases to return
            
        Returns:
            list: List of key phrases
        """
        if sentiment_type != 'all':
            filtered_df = df[df['sentiment_label'] == sentiment_type.capitalize()]
        else:
            filtered_df = df
        
        # Combine all text
        all_text = ' '.join(filtered_df[text_column].astype(str).tolist())
        
        # Simple word frequency analysis
        words = re.findall(r'\b\w+\b', all_text.lower())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
        
        words = [word for word in words if word not in stop_words and len(word) > 2]
        
        # Count word frequency
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency and return top phrases
        top_phrases = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        return [phrase[0] for phrase in top_phrases]
