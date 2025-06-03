import pandas as pd
import numpy as np
from collections import Counter
import re

class InsightsGenerator:
    """Generates actionable insights and recommendations from sentiment analysis results."""
    
    def __init__(self):
        self.insights = {}
        self.recommendations = {}
    
    def generate_insights(self, df, text_column):
        """
        Generate comprehensive insights from sentiment analysis results.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            text_column (str): Name of the text column
            
        Returns:
            dict: Dictionary containing various insights
        """
        insights = {
            'overview': self._generate_overview_insights(df),
            'content_analysis': self._analyze_content_patterns(df, text_column),
            'positive_recommendations': self._generate_positive_recommendations(df, text_column),
            'negative_recommendations': self._generate_negative_recommendations(df, text_column)
        }
        
        return insights
    
    def _generate_overview_insights(self, df):
        """Generate high-level overview insights."""
        insights = []
        
        total_posts = len(df)
        positive_count = len(df[df['sentiment_label'] == 'Positive'])
        negative_count = len(df[df['sentiment_label'] == 'Negative'])
        neutral_count = len(df[df['sentiment_label'] == 'Neutral'])
        
        positive_pct = (positive_count / total_posts) * 100
        negative_pct = (negative_count / total_posts) * 100
        neutral_pct = (neutral_count / total_posts) * 100
        
        avg_compound = df['compound_score'].mean()
        
        # Overall sentiment
        if positive_pct > 50:
            insights.append(f"🎉 Great news! {positive_pct:.1f}% of your posts have positive sentiment.")
        elif negative_pct > 50:
            insights.append(f"⚠️ {negative_pct:.1f}% of your posts have negative sentiment - this needs attention.")
        else:
            insights.append(f"📊 Your content has mixed sentiment: {positive_pct:.1f}% positive, {negative_pct:.1f}% negative.")
        
        # Compound score insights
        if avg_compound > 0.1:
            insights.append(f"📈 Your average sentiment score ({avg_compound:.3f}) indicates generally positive reception.")
        elif avg_compound < -0.1:
            insights.append(f"📉 Your average sentiment score ({avg_compound:.3f}) suggests room for improvement.")
        else:
            insights.append(f"📊 Your average sentiment score ({avg_compound:.3f}) is neutral - balanced content approach.")
        
        # Distribution insights
        if neutral_pct > 40:
            insights.append(f"💭 {neutral_pct:.1f}% of your posts are neutral - consider adding more emotional elements.")
        
        return insights
    
    def _analyze_content_patterns(self, df, text_column):
        """Analyze content patterns and themes."""
        insights = []
        
        # Analyze top performing content
        top_positive = df[df['sentiment_label'] == 'Positive'].nlargest(3, 'compound_score')
        top_negative = df[df['sentiment_label'] == 'Negative'].nsmallest(3, 'compound_score')
        
        # Extract common words from positive posts
        positive_words = self._extract_common_words(
            df[df['sentiment_label'] == 'Positive'][text_column]
        )
        
        # Extract common words from negative posts
        negative_words = self._extract_common_words(
            df[df['sentiment_label'] == 'Negative'][text_column]
        )
        
        if positive_words:
            insights.append(f"🌟 Most positive posts mention: {', '.join(positive_words[:5])}")
        
        if negative_words:
            insights.append(f"⚠️ Negative posts often include: {', '.join(negative_words[:5])}")
        
        # Analyze post length impact
        df['text_length'] = df[text_column].astype(str).str.len()
        length_sentiment = df.groupby('sentiment_label')['text_length'].mean()
        
        if 'Positive' in length_sentiment and 'Negative' in length_sentiment:
            if length_sentiment['Positive'] > length_sentiment['Negative']:
                insights.append("📝 Longer posts tend to receive more positive sentiment.")
            else:
                insights.append("📝 Shorter posts tend to receive more positive sentiment.")
        
        return insights
    
    def _extract_common_words(self, text_series, top_n=10):
        """Extract common words from a series of texts."""
        # Combine all text
        all_text = ' '.join(text_series.astype(str).tolist()).lower()
        
        # Extract words (simple tokenization)
        words = re.findall(r'\b\w+\b', all_text)
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 
            'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 
            'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 
            'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'am', 'just', 'so',
            'very', 'really', 'now', 'here', 'there', 'when', 'where', 'why', 'how'
        }
        
        # Filter words
        filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
        
        # Count frequency
        word_counts = Counter(filtered_words)
        
        # Return top words
        return [word for word, count in word_counts.most_common(top_n)]
    
    def _generate_positive_recommendations(self, df, text_column):
        """Generate recommendations based on positive content."""
        recommendations = []
        
        positive_df = df[df['sentiment_label'] == 'Positive']
        
        if len(positive_df) > 0:
            # Find common themes in positive posts
            positive_words = self._extract_common_words(positive_df[text_column], top_n=5)
            
            if positive_words:
                recommendations.append(
                    f"Create more content about: {', '.join(positive_words[:3])}"
                )
            
            # Analyze timing if date column exists
            date_columns = positive_df.select_dtypes(include=['datetime64']).columns.tolist()
            if date_columns:
                date_col = date_columns[0]
                positive_df['hour'] = positive_df[date_col].dt.hour
                best_hours = positive_df['hour'].mode().tolist()[:2]
                if best_hours:
                    recommendations.append(
                        f"Post during peak positive hours: {', '.join(map(str, best_hours))}:00"
                    )
            
            # Analyze high-performing post characteristics
            avg_positive_score = positive_df['compound_score'].mean()
            high_performers = positive_df[positive_df['compound_score'] > avg_positive_score]
            
            if len(high_performers) > 0:
                avg_length = high_performers[text_column].astype(str).str.len().mean()
                recommendations.append(
                    f"Optimal post length for positive sentiment: {int(avg_length)} characters"
                )
        
        if not recommendations:
            recommendations.append("Continue monitoring positive content patterns as your dataset grows.")
        
        return recommendations
    
    def _generate_negative_recommendations(self, df, text_column):
        """Generate recommendations to avoid negative content."""
        recommendations = []
        
        negative_df = df[df['sentiment_label'] == 'Negative']
        
        if len(negative_df) > 0:
            # Find common themes in negative posts
            negative_words = self._extract_common_words(negative_df[text_column], top_n=5)
            
            if negative_words:
                recommendations.append(
                    f"Avoid topics related to: {', '.join(negative_words[:3])}"
                )
            
            # Analyze timing patterns
            date_columns = negative_df.select_dtypes(include=['datetime64']).columns.tolist()
            if date_columns:
                date_col = date_columns[0]
                negative_df['hour'] = negative_df[date_col].dt.hour
                problematic_hours = negative_df['hour'].mode().tolist()[:2]
                if problematic_hours:
                    recommendations.append(
                        f"Be cautious posting during: {', '.join(map(str, problematic_hours))}:00"
                    )
            
            # Content length analysis
            avg_length = negative_df[text_column].astype(str).str.len().mean()
            overall_avg = df[text_column].astype(str).str.len().mean()
            
            if avg_length > overall_avg * 1.2:
                recommendations.append("Consider shorter posts to avoid negative sentiment")
            elif avg_length < overall_avg * 0.8:
                recommendations.append("Consider adding more detail to avoid negative reactions")
        
        if not recommendations:
            recommendations.append("Great! No significant negative patterns detected.")
        
        return recommendations
    
    def generate_strategies(self, df):
        """Generate actionable strategies for content improvement."""
        strategies = []
        
        # Strategy 1: Content Optimization
        positive_pct = (len(df[df['sentiment_label'] == 'Positive']) / len(df)) * 100
        
        if positive_pct < 40:
            strategies.append({
                'title': 'Increase Positive Content',
                'goal': 'Improve overall sentiment ratio to 60%+ positive',
                'action': 'Analyze top-performing positive posts and replicate their themes, tone, and structure',
                'outcome': 'Higher engagement rates and improved brand perception'
            })
        
        # Strategy 2: Engagement Optimization
        avg_confidence = df['confidence'].mean()
        
        if avg_confidence < 0.7:
            strategies.append({
                'title': 'Enhance Content Clarity',
                'goal': 'Increase sentiment confidence scores to 80%+',
                'action': 'Use more definitive language and clear emotional indicators in posts',
                'outcome': 'More predictable audience reactions and better engagement'
            })
        
        # Strategy 3: Content Consistency
        sentiment_variance = df['compound_score'].std()
        
        if sentiment_variance > 0.4:
            strategies.append({
                'title': 'Standardize Content Quality',
                'goal': 'Reduce sentiment score variance for consistent performance',
                'action': 'Develop content templates and review processes for quality control',
                'outcome': 'More reliable content performance and audience trust'
            })
        
        # Strategy 4: Timing Optimization
        date_columns = df.select_dtypes(include=['datetime64']).columns.tolist()
        if date_columns:
            strategies.append({
                'title': 'Optimize Posting Schedule',
                'goal': 'Maximize positive sentiment through strategic timing',
                'action': 'Focus posting during identified high-positive-sentiment time windows',
                'outcome': 'Improved reach and engagement through better timing'
            })
        
        return strategies
    
    def generate_report(self, df, insights):
        """Generate a comprehensive text report."""
        report_lines = []
        
        report_lines.append("SOCIAL MEDIA SENTIMENT ANALYSIS REPORT")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        # Summary statistics
        total_posts = len(df)
        positive_count = len(df[df['sentiment_label'] == 'Positive'])
        negative_count = len(df[df['sentiment_label'] == 'Negative'])
        neutral_count = len(df[df['sentiment_label'] == 'Neutral'])
        
        report_lines.append("SUMMARY STATISTICS")
        report_lines.append("-" * 20)
        report_lines.append(f"Total Posts Analyzed: {total_posts}")
        report_lines.append(f"Positive Posts: {positive_count} ({positive_count/total_posts*100:.1f}%)")
        report_lines.append(f"Neutral Posts: {neutral_count} ({neutral_count/total_posts*100:.1f}%)")
        report_lines.append(f"Negative Posts: {negative_count} ({negative_count/total_posts*100:.1f}%)")
        report_lines.append(f"Average Sentiment Score: {df['compound_score'].mean():.3f}")
        report_lines.append("")
        
        # Key insights
        report_lines.append("KEY INSIGHTS")
        report_lines.append("-" * 12)
        for insight in insights['overview']:
            report_lines.append(f"• {insight}")
        report_lines.append("")
        
        for insight in insights['content_analysis']:
            report_lines.append(f"• {insight}")
        report_lines.append("")
        
        # Recommendations
        report_lines.append("RECOMMENDATIONS")
        report_lines.append("-" * 15)
        report_lines.append("\nDO MORE OF:")
        for rec in insights['positive_recommendations']:
            report_lines.append(f"✓ {rec}")
        
        report_lines.append("\nCONSIDER AVOIDING:")
        for rec in insights['negative_recommendations']:
            report_lines.append(f"⚠ {rec}")
        
        report_lines.append("")
        report_lines.append("-" * 50)
        report_lines.append("Report generated by Social Media Sentiment Analysis Tool")
        
        return "\n".join(report_lines)
