import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import DataProcessor
from utils.sentiment_analyzer import SentimentAnalyzer
from utils.visualizations import Visualizer
from utils.insights_generator import InsightsGenerator

# Page configuration
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'sentiment_results' not in st.session_state:
    st.session_state.sentiment_results = None
if 'selected_column' not in st.session_state:
    st.session_state.selected_column = None

def main():
    st.title("📊 Social Media Sentiment Analysis Tool")
    st.markdown("---")
    
    # Create tabs for navigation
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏠 Home", 
        "📁 Dataset Upload", 
        "📈 Analysis & Visualizations", 
        "💡 Insights & Recommendations"
    ])
    
    with tab1:
        show_home_page()
    
    with tab2:
        show_upload_page()
    
    with tab3:
        show_analysis_page()
    
    with tab4:
        show_insights_page()

def show_home_page():
    st.header("Welcome to Social Media Sentiment Analysis Tool")
    
    # Flowchart section
    st.subheader("🔄 How It Works")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("""
        ### Step-by-Step Process:
        
        1. **📤 Upload Dataset** - Upload your CSV file containing social media posts
        2. **🧹 Data Preprocessing** - Automatic handling of missing values, outliers, and data formatting
        3. **🎯 Column Selection** - Choose the text column containing your social media posts
        4. **🤖 Sentiment Analysis** - Apply VADER sentiment analysis to analyze emotions
        5. **📊 Visualization** - View interactive charts and graphs of sentiment trends
        6. **💭 Recommendations** - Get actionable insights for content strategy
        """)
    
    with col2:
        # Simple flowchart representation
        st.markdown("""
        ```
        📊 CSV File
            ↓
        🧹 Clean Data
            ↓
        🎯 Select Column
            ↓
        🤖 VADER Analysis
            ↓
        📈 Visualizations
            ↓
        💡 Insights
        