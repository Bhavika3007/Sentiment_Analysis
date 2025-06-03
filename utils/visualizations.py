import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class Visualizer:
    """Creates interactive visualizations for sentiment analysis results."""
    
    def __init__(self):
        self.color_palette = {
            'Positive': '#2E8B57',    # Sea Green
            'Neutral': '#4682B4',     # Steel Blue
            'Negative': '#CD5C5C',    # Indian Red
            'background': '#F8F9FA'
        }
    
    def create_sentiment_pie_chart(self, df):
        """
        Create a pie chart showing sentiment distribution.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            
        Returns:
            plotly.graph_objects.Figure: Pie chart figure
        """
        sentiment_counts = df['sentiment_label'].value_counts()
        
        fig = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            title="Sentiment Distribution",
            color=sentiment_counts.index,
            color_discrete_map=self.color_palette
        )
        
        fig.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )
        
        fig.update_layout(
            showlegend=True,
            height=400,
            font=dict(size=12)
        )
        
        return fig
    
    def create_sentiment_bar_chart(self, df):
        """
        Create a bar chart comparing average sentiment scores.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            
        Returns:
            plotly.graph_objects.Figure: Bar chart figure
        """
        # Calculate average scores by sentiment label
        avg_scores = df.groupby('sentiment_label')[['positive', 'neutral', 'negative']].mean()
        
        fig = go.Figure()
        
        # Add bars for each score type
        fig.add_trace(go.Bar(
            name='Positive Score',
            x=avg_scores.index,
            y=avg_scores['positive'],
            marker_color='#2E8B57'
        ))
        
        fig.add_trace(go.Bar(
            name='Neutral Score',
            x=avg_scores.index,
            y=avg_scores['neutral'],
            marker_color='#4682B4'
        ))
        
        fig.add_trace(go.Bar(
            name='Negative Score',
            x=avg_scores.index,
            y=avg_scores['negative'],
            marker_color='#CD5C5C'
        ))
        
        fig.update_layout(
            title='Average Sentiment Scores by Category',
            xaxis_title='Sentiment Category',
            yaxis_title='Average Score',
            barmode='group',
            height=400,
            showlegend=True
        )
        
        return fig
    
    def create_sentiment_timeseries(self, df, date_column):
        """
        Create a time series plot of sentiment over time.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            date_column (str): Name of the date column
            
        Returns:
            plotly.graph_objects.Figure: Time series figure
        """
        # Prepare data for time series
        df_time = df.copy()
        df_time[date_column] = pd.to_datetime(df_time[date_column])
        
        # Group by date and sentiment, count occurrences
        time_sentiment = df_time.groupby([df_time[date_column].dt.date, 'sentiment_label']).size().reset_index(name='count')
        time_sentiment['date'] = pd.to_datetime(time_sentiment[date_column])
        
        fig = px.line(
            time_sentiment,
            x='date',
            y='count',
            color='sentiment_label',
            title='Sentiment Trends Over Time',
            color_discrete_map=self.color_palette
        )
        
        fig.update_layout(
            xaxis_title='Date',
            yaxis_title='Number of Posts',
            height=400,
            hovermode='x unified'
        )
        
        return fig
    
    def create_compound_score_histogram(self, df):
        """
        Create a histogram of compound scores.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            
        Returns:
            plotly.graph_objects.Figure: Histogram figure
        """
        fig = px.histogram(
            df,
            x='compound_score',
            nbins=30,
            title='Distribution of Compound Sentiment Scores',
            color_discrete_sequence=['#4682B4']
        )
        
        fig.update_layout(
            xaxis_title='Compound Score',
            yaxis_title='Frequency',
            height=400
        )
        
        # Add vertical lines for sentiment boundaries
        fig.add_vline(x=0.05, line_dash="dash", line_color="green", 
                      annotation_text="Positive Threshold")
        fig.add_vline(x=-0.05, line_dash="dash", line_color="red", 
                      annotation_text="Negative Threshold")
        
        return fig
    
    def create_sentiment_heatmap(self, df, date_column=None):
        """
        Create a heatmap showing sentiment patterns.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            date_column (str): Optional date column for time-based heatmap
            
        Returns:
            plotly.graph_objects.Figure: Heatmap figure
        """
        if date_column and date_column in df.columns:
            # Time-based heatmap
            df_heat = df.copy()
            df_heat[date_column] = pd.to_datetime(df_heat[date_column])
            df_heat['hour'] = df_heat[date_column].dt.hour
            df_heat['day_of_week'] = df_heat[date_column].dt.day_name()
            
            # Create pivot table for heatmap
            heatmap_data = df_heat.groupby(['day_of_week', 'hour'])['compound_score'].mean().reset_index()
            pivot_data = heatmap_data.pivot(index='day_of_week', columns='hour', values='compound_score')
            
            # Reorder days of week
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            pivot_data = pivot_data.reindex(day_order)
            
            fig = px.imshow(
                pivot_data,
                title='Average Sentiment by Day and Hour',
                labels=dict(x="Hour of Day", y="Day of Week", color="Avg Compound Score"),
                color_continuous_scale='RdYlGn'
            )
        else:
            # Simple correlation heatmap
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            correlation_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(
                correlation_matrix,
                title='Correlation Matrix of Numeric Features',
                color_continuous_scale='RdBu'
            )
        
        fig.update_layout(height=400)
        
        return fig
    
    def create_confidence_scatter(self, df):
        """
        Create a scatter plot of compound score vs confidence.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            
        Returns:
            plotly.graph_objects.Figure: Scatter plot figure
        """
        fig = px.scatter(
            df,
            x='compound_score',
            y='confidence',
            color='sentiment_label',
            title='Sentiment Score vs Confidence',
            color_discrete_map=self.color_palette,
            hover_data=['positive', 'neutral', 'negative']
        )
        
        fig.update_layout(
            xaxis_title='Compound Score',
            yaxis_title='Confidence',
            height=400
        )
        
        return fig
    
    def create_sentiment_comparison_chart(self, df, groupby_column):
        """
        Create a comparison chart of sentiment across different groups.
        
        Args:
            df (pd.DataFrame): Dataframe with sentiment results
            groupby_column (str): Column to group by
            
        Returns:
            plotly.graph_objects.Figure: Comparison chart figure
        """
        if groupby_column not in df.columns:
            return None
        
        # Calculate sentiment percentages by group
        group_sentiment = df.groupby([groupby_column, 'sentiment_label']).size().unstack(fill_value=0)
        group_sentiment_pct = group_sentiment.div(group_sentiment.sum(axis=1), axis=0) * 100
        
        fig = go.Figure()
        
        for sentiment in ['Positive', 'Neutral', 'Negative']:
            if sentiment in group_sentiment_pct.columns:
                fig.add_trace(go.Bar(
                    name=sentiment,
                    x=group_sentiment_pct.index,
                    y=group_sentiment_pct[sentiment],
                    marker_color=self.color_palette[sentiment]
                ))
        
        fig.update_layout(
            title=f'Sentiment Distribution by {groupby_column}',
            xaxis_title=groupby_column,
            yaxis_title='Percentage',
            barmode='stack',
            height=400
        )
        
        return fig
