import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import DataProcessor
from utils.sentiment_analyzer import SentimentAnalyzer
from utils.visualizations import Visualizer
from utils.insights_generator import InsightsGenerator
import time

# Page configuration
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    /* Main container styling */
    .main > div {
        padding-top: 2rem;
    }
    
    /* Custom card styling */
    .custom-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        color: white;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa726 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        color: white;
        text-align: center;
        margin: 1rem 0;
        transition: transform 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
    }
    
    /* Animated gradient background */
    .hero-section {
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        padding: 3rem 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Progress bar styling */
    .progress-bar {
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1);
        height: 6px;
        border-radius: 3px;
        margin: 1rem 0;
        animation: shimmer 2s infinite;
    }
    
    @keyframes shimmer {
        0% { background-position: -200px 0; }
        100% { background-position: calc(200px + 100%) 0; }
    }
    
    /* Button animations */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        padding: 0.5rem 1rem;
        border: none;
    }
    
    /* Metric styling */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 50%, #fecfef 100%);
        border: 1px solid rgba(255,255,255,0.2);
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* File uploader styling */
    .uploadedFile {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Success/Info/Warning message styling */
    .stSuccess {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
        border-radius: 10px;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #3498db 0%, #85c1e9 100%);
        border-radius: 10px;
    }
    
    .stWarning {
        background: linear-gradient(135deg, #f39c12 0%, #f7dc6f 100%);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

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
    # Hero section with animated gradient
    st.markdown("""
    <div class="hero-section">
        <h1 style="font-size: 3rem; margin-bottom: 1rem;">📊 Social Media Sentiment Analysis</h1>
        <h3 style="margin-bottom: 2rem; opacity: 0.9;">Transform your social media data into actionable insights with AI-powered sentiment analysis</h3>
        <div class="progress-bar"></div>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature highlights with interactive cards
    st.markdown("### ✨ Key Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>🚀 Instant Analysis</h4>
            <p>Upload your CSV and get sentiment analysis in seconds</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>📈 Interactive Visualizations</h4>
            <p>Beautiful charts and graphs to understand your data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h4>💡 Smart Insights</h4>
            <p>AI-powered recommendations for content strategy</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Animated step-by-step process
    st.markdown("### 🔄 How It Works")
    
    # Create interactive steps with progress indicators
    steps = [
        {"icon": "📤", "title": "Upload Dataset", "desc": "Upload your CSV file containing social media posts"},
        {"icon": "🧹", "title": "Data Preprocessing", "desc": "Automatic handling of missing values, outliers, and data formatting"},
        {"icon": "🎯", "title": "Column Selection", "desc": "Choose the text column containing your social media posts"},
        {"icon": "🤖", "title": "VADER Analysis", "desc": "Apply VADER sentiment analysis to analyze emotions"},
        {"icon": "📊", "title": "Visualization", "desc": "View interactive charts and graphs of sentiment trends"},
        {"icon": "💭", "title": "Recommendations", "desc": "Get actionable insights for content strategy"}
    ]
    
    # Create animated step cards
    for i, step in enumerate(steps):
        col1, col2 = st.columns([1, 4])
        with col1:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                width: 80px;
                height: 80px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 2rem;
                color: white;
                margin: 1rem auto;
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            ">
                {step['icon']}
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                padding: 1.5rem;
                border-radius: 12px;
                margin: 1rem 0;
                color: white;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            ">
                <h4 style="margin: 0 0 0.5rem 0;">{i+1}. {step['title']}</h4>
                <p style="margin: 0; opacity: 0.9;">{step['desc']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Who uses this app section with enhanced cards
    st.markdown("### 👥 Who Uses This Tool?")
    
    users = [
        {
            "title": "📱 Social Media Managers",
            "items": ["Track brand sentiment", "Monitor engagement", "Plan content strategy"],
            "gradient": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"
        },
        {
            "title": "🌟 Influencers", 
            "items": ["Analyze audience reactions", "Optimize content topics", "Improve engagement rates"],
            "gradient": "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
        },
        {
            "title": "📊 Digital Marketers",
            "items": ["Campaign performance", "Audience insights", "ROI optimization"],
            "gradient": "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"
        },
        {
            "title": "✍️ Content Creators",
            "items": ["Content effectiveness", "Audience preferences", "Growth strategies"],
            "gradient": "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)"
        }
    ]
    
    col1, col2 = st.columns(2)
    
    for i, user in enumerate(users):
        with col1 if i % 2 == 0 else col2:
            items_html = "".join([f"<li>{item}</li>" for item in user['items']])
            st.markdown(f"""
            <div style="
                background: {user['gradient']};
                padding: 2rem;
                border-radius: 15px;
                margin: 1rem 0;
                color: white;
                box-shadow: 0 8px 25px rgba(0,0,0,0.1);
                transition: transform 0.3s ease;
            ">
                <h4 style="margin: 0 0 1rem 0; font-size: 1.3rem;">{user['title']}</h4>
                <ul style="margin: 0; padding-left: 1.5rem;">
                    {items_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    # Call-to-action section
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; padding: 2rem;">
            <h3 style="color: #667eea;">Ready to get started?</h3>
            <p style="font-size: 1.1rem; color: #666;">Upload your social media data and discover insights that can transform your content strategy!</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            st.balloons()
            st.success("Navigate to the 'Dataset Upload' tab to begin!")

def show_upload_page():
    # Enhanced header with progress indicator
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    ">
        <h2 style="margin: 0;">📁 Dataset Upload & Processing</h2>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Upload your social media data and let AI do the magic!</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Progress steps indicator
    if st.session_state.processed_data is None and st.session_state.sentiment_results is None:
        step = 1
    elif st.session_state.processed_data is not None and st.session_state.sentiment_results is None:
        step = 2
    else:
        step = 3
    
    # Progress bar
    progress_html = f"""
    <div style="margin: 2rem 0;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 1rem;">
            <span style="color: {'#667eea' if step >= 1 else '#ccc'}; font-weight: bold;">1. Upload File</span>
            <span style="color: {'#667eea' if step >= 2 else '#ccc'}; font-weight: bold;">2. Process Data</span>
            <span style="color: {'#667eea' if step >= 3 else '#ccc'}; font-weight: bold;">3. Analyze Sentiment</span>
        </div>
        <div style="background: #e0e0e0; height: 8px; border-radius: 4px;">
            <div style="background: linear-gradient(90deg, #667eea, #764ba2); height: 100%; width: {(step/3)*100}%; border-radius: 4px; transition: width 0.5s ease;"></div>
        </div>
    </div>
    """
    st.markdown(progress_html, unsafe_allow_html=True)
    
    # File upload section with enhanced styling
    st.markdown("### 📤 Step 1: Upload Your Dataset")
    uploaded_file = st.file_uploader(
        "Choose a CSV file containing your social media data",
        type=['csv'],
        help="Upload a CSV file with columns containing text data (posts, comments, etc.)"
    )
    
    if uploaded_file is not None:
        try:
            # Load the data with progress indicator
            with st.spinner("Loading your dataset..."):
                df = pd.read_csv(uploaded_file)
                time.sleep(0.5)  # Brief pause for UX
            
            # Success message with metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0; font-size: 2rem;">{len(df)}</h3>
                    <p style="margin: 0;">Total Rows</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0; font-size: 2rem;">{len(df.columns)}</h3>
                    <p style="margin: 0;">Columns</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0; font-size: 2rem;">{df.memory_usage(deep=True).sum() / 1024**2:.1f}</h3>
                    <p style="margin: 0;">MB Size</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.success("File uploaded successfully!")
            
            # Enhanced data preview with expandable section
            with st.expander("📋 View Dataset Preview", expanded=True):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Data quality assessment with visual indicators
            st.markdown("### 📊 Data Quality Assessment")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Missing values visualization
                missing_data = df.isnull().sum()
                missing_pct = (missing_data / len(df) * 100).round(1)
                
                if missing_data.sum() > 0:
                    st.markdown("**Missing Values:**")
                    for col, count in missing_data[missing_data > 0].items():
                        pct = missing_pct[col]
                        color = "#ff6b6b" if pct > 20 else "#ffa726" if pct > 5 else "#4caf50"
                        st.markdown(f"""
                        <div style="
                            background: {color};
                            color: white;
                            padding: 0.5rem 1rem;
                            margin: 0.3rem 0;
                            border-radius: 8px;
                            font-size: 0.9rem;
                        ">
                            {col}: {count} missing ({pct}%)
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style="
                        background: #4caf50;
                        color: white;
                        padding: 1rem;
                        border-radius: 8px;
                        text-align: center;
                    ">
                        ✅ No missing values detected!
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                # Data types summary
                st.markdown("**Column Types:**")
                dtype_summary = df.dtypes.value_counts()
                for dtype, count in dtype_summary.items():
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        color: white;
                        padding: 0.5rem 1rem;
                        margin: 0.3rem 0;
                        border-radius: 8px;
                        font-size: 0.9rem;
                    ">
                        {dtype}: {count} columns
                    </div>
                    """, unsafe_allow_html=True)
            
            # Enhanced data preprocessing section
            st.markdown("### 🧹 Step 2: Data Preprocessing")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("🧹 Process Data", type="primary", use_container_width=True):
                    # Animated processing
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Simulate processing steps with progress
                    steps = [
                        "Analyzing data structure...",
                        "Handling missing values...",
                        "Detecting and processing outliers...",
                        "Converting date columns...",
                        "Cleaning text data...",
                        "Finalizing preprocessing..."
                    ]
                    
                    processor = DataProcessor()
                    
                    for i, step in enumerate(steps):
                        status_text.text(step)
                        progress_bar.progress((i + 1) / len(steps))
                        time.sleep(0.3)
                    
                    processed_df = processor.preprocess_data(df)
                    st.session_state.processed_data = processed_df
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Show success with confetti
                    st.balloons()
                    st.success("Data preprocessing completed successfully!")
                    
                    # Show preprocessing summary in an attractive format
                    st.markdown("### 🔄 Preprocessing Summary")
                    preprocessing_log = processor.get_preprocessing_summary()
                    
                    for log_entry in preprocessing_log:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
                            padding: 0.8rem 1.2rem;
                            margin: 0.5rem 0;
                            border-radius: 10px;
                            border-left: 4px solid #667eea;
                        ">
                            • {log_entry}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show processed data preview
                    with st.expander("📊 View Processed Data", expanded=True):
                        st.dataframe(processed_df.head(10), use_container_width=True)
        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            st.info("Please ensure your file is a valid CSV format.")
    
    # Enhanced column selection for sentiment analysis
    if st.session_state.processed_data is not None:
        st.markdown("### 🎯 Step 3: Select Text Column for Analysis")
        
        df = st.session_state.processed_data
        text_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        if text_columns:
            # Enhanced column selection with preview
            col1, col2 = st.columns([1, 2])
            
            with col1:
                selected_column = st.selectbox(
                    "Choose the text column:",
                    options=text_columns,
                    help="Select the column containing social media posts or comments"
                )
                
                if selected_column:
                    st.session_state.selected_column = selected_column
                    
                    # Column statistics
                    non_null_count = df[selected_column].notna().sum()
                    avg_length = df[selected_column].astype(str).str.len().mean()
                    
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                        padding: 1rem;
                        border-radius: 10px;
                        color: white;
                        margin: 1rem 0;
                    ">
                        <h4 style="margin: 0 0 0.5rem 0;">Column Stats</h4>
                        <p style="margin: 0;">Valid entries: {non_null_count}</p>
                        <p style="margin: 0;">Avg length: {avg_length:.0f} chars</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                if selected_column:
                    # Show sample text in attractive cards
                    st.markdown("**Sample text from selected column:**")
                    sample_texts = df[selected_column].dropna().head(3)
                    
                    for i, text in enumerate(sample_texts, 1):
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
                            padding: 1rem;
                            border-radius: 10px;
                            margin: 0.5rem 0;
                            border-left: 4px solid #667eea;
                        ">
                            <strong>Sample {i}:</strong><br>
                            {str(text)[:300]}{'...' if len(str(text)) > 300 else ''}
                        </div>
                        """, unsafe_allow_html=True)
            
            # Enhanced sentiment analysis section
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("🤖 Analyze Sentiment", type="primary", use_container_width=True):
                    # Animated sentiment analysis
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    analysis_steps = [
                        "Initializing VADER sentiment analyzer...",
                        "Preprocessing text data...",
                        "Calculating sentiment scores...",
                        "Classifying sentiment labels...",
                        "Computing confidence scores...",
                        "Generating insights..."
                    ]
                    
                    analyzer = SentimentAnalyzer()
                    
                    for i, step in enumerate(analysis_steps):
                        status_text.text(step)
                        progress_bar.progress((i + 1) / len(analysis_steps))
                        time.sleep(0.4)
                    
                    sentiment_results = analyzer.analyze_sentiment(df, selected_column)
                    st.session_state.sentiment_results = sentiment_results
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Show success with celebration
                    st.balloons()
                    st.success("Sentiment analysis completed successfully!")
                    
                    # Enhanced results display
                    summary = analyzer.get_sentiment_summary(sentiment_results)
                    
                    st.markdown("### 📊 Analysis Results")
                    
                    # Animated metrics cards
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
                            padding: 1.5rem;
                            border-radius: 12px;
                            color: white;
                            text-align: center;
                            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                        ">
                            <h2 style="margin: 0; font-size: 2.5rem;">{summary['positive_count']}</h2>
                            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem;">Positive Posts</p>
                            <p style="margin: 0; font-size: 0.9rem; opacity: 0.8;">{summary['positive_percentage']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #3498db 0%, #85c1e9 100%);
                            padding: 1.5rem;
                            border-radius: 12px;
                            color: white;
                            text-align: center;
                            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                        ">
                            <h2 style="margin: 0; font-size: 2.5rem;">{summary['neutral_count']}</h2>
                            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem;">Neutral Posts</p>
                            <p style="margin: 0; font-size: 0.9rem; opacity: 0.8;">{summary['neutral_percentage']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #e74c3c 0%, #f1948a 100%);
                            padding: 1.5rem;
                            border-radius: 12px;
                            color: white;
                            text-align: center;
                            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                        ">
                            <h2 style="margin: 0; font-size: 2.5rem;">{summary['negative_count']}</h2>
                            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem;">Negative Posts</p>
                            <p style="margin: 0; font-size: 0.9rem; opacity: 0.8;">{summary['negative_percentage']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Additional insights
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            padding: 1rem;
                            border-radius: 10px;
                            color: white;
                            text-align: center;
                        ">
                            <h4 style="margin: 0;">Average Sentiment Score</h4>
                            <h3 style="margin: 0.5rem 0 0 0;">{summary['average_compound_score']:.3f}</h3>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                            padding: 1rem;
                            border-radius: 10px;
                            color: white;
                            text-align: center;
                        ">
                            <h4 style="margin: 0;">Average Confidence</h4>
                            <h3 style="margin: 0.5rem 0 0 0;">{summary['average_confidence']:.3f}</h3>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #f39c12 0%, #f7dc6f 100%);
                padding: 2rem;
                border-radius: 15px;
                color: white;
                text-align: center;
            ">
                <h3 style="margin: 0;">No text columns found!</h3>
                <p style="margin: 0.5rem 0 0 0;">Please upload a dataset with text columns containing social media posts.</p>
            </div>
            """, unsafe_allow_html=True)

def show_analysis_page():
    # Enhanced header
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 50%, #fecfef 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    ">
        <h2 style="margin: 0;">📈 Interactive Visualizations & Analysis</h2>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Explore your sentiment data through beautiful interactive charts</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.sentiment_results is None:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 3rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin: 2rem 0;
        ">
            <h3 style="margin: 0 0 1rem 0;">No Analysis Data Available</h3>
            <p style="margin: 0 0 2rem 0; font-size: 1.1rem;">Please upload and analyze a dataset first in the 'Dataset Upload' tab.</p>
            <div style="background: rgba(255,255,255,0.2); padding: 1rem; border-radius: 10px;">
                <p style="margin: 0; font-size: 0.9rem;">💡 Tip: Make sure to complete all steps in the upload process before viewing visualizations</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return
    
    df = st.session_state.sentiment_results
    text_column = st.session_state.selected_column
    
    # Create visualizer
    visualizer = Visualizer()
    
    # Summary metrics
    st.subheader("📊 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        total_posts = len(df)
        st.metric("Total Posts", total_posts)
    
    with col2:
        avg_compound = df['compound_score'].mean()
        st.metric("Avg Sentiment Score", f"{avg_compound:.3f}")
    
    with col3:
        avg_confidence = df['confidence'].mean()
        st.metric("Avg Confidence", f"{avg_confidence:.3f}")
    
    with col4:
        most_common_sentiment = df['sentiment_label'].mode().iloc[0]
        st.metric("Most Common", most_common_sentiment)
    
    # Visualizations
    st.subheader("📊 Visualizations")
    
    # Row 1: Pie chart and bar chart
    col1, col2 = st.columns(2)
    
    with col1:
        fig_pie = visualizer.create_sentiment_pie_chart(df)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_bar = visualizer.create_sentiment_bar_chart(df)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Row 2: Histogram and confidence scatter
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hist = visualizer.create_compound_score_histogram(df)
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        fig_scatter = visualizer.create_confidence_scatter(df)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Time series if date column exists
    date_columns = df.select_dtypes(include=['datetime64']).columns.tolist()
    if date_columns:
        st.subheader("📅 Time Series Analysis")
        date_column = st.selectbox("Select date column for time analysis:", date_columns)
        
        if date_column:
            fig_time = visualizer.create_sentiment_timeseries(df, date_column)
            st.plotly_chart(fig_time, use_container_width=True)
            
            # Heatmap
            fig_heatmap = visualizer.create_sentiment_heatmap(df, date_column)
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Detailed results table
    st.subheader("📋 Detailed Results")
    
    # Filter options
    col1, col2 = st.columns(2)
    with col1:
        sentiment_filter = st.selectbox(
            "Filter by sentiment:",
            options=['All', 'Positive', 'Negative', 'Neutral']
        )
    
    with col2:
        min_confidence = st.slider("Minimum confidence:", 0.0, 1.0, 0.0, 0.1)
    
    # Apply filters
    filtered_df = df.copy()
    if sentiment_filter != 'All':
        filtered_df = filtered_df[filtered_df['sentiment_label'] == sentiment_filter]
    
    filtered_df = filtered_df[filtered_df['confidence'] >= min_confidence]
    
    # Show filtered results
    display_columns = [text_column, 'sentiment_label', 'compound_score', 'confidence', 'positive', 'neutral', 'negative']
    st.dataframe(
        filtered_df[display_columns].round(3),
        use_container_width=True
    )

def show_insights_page():
    # Enhanced header with gradient
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    ">
        <h2 style="margin: 0;">💡 AI-Powered Insights & Recommendations</h2>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Transform your sentiment analysis into actionable content strategies</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.sentiment_results is None:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
            padding: 3rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin: 2rem 0;
        ">
            <h3 style="margin: 0 0 1rem 0;">Ready to Generate Insights?</h3>
            <p style="margin: 0 0 2rem 0; font-size: 1.1rem;">Complete the sentiment analysis first to unlock powerful AI recommendations</p>
            <div style="background: rgba(255,255,255,0.2); padding: 1rem; border-radius: 10px;">
                <p style="margin: 0; font-size: 0.9rem;">Navigate to 'Dataset Upload' → Process your data → Analyze sentiment</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return
    
    df = st.session_state.sentiment_results
    text_column = st.session_state.selected_column
    
    # Generate insights
    insights_generator = InsightsGenerator()
    insights = insights_generator.generate_insights(df, text_column)
    
    # Enhanced key insights with animated cards
    st.markdown("### 🔍 Key Insights")
    
    # Overview insights in colorful cards
    for i, insight in enumerate(insights['overview']):
        gradient = [
            "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
            "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)",
            "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)",
            "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)"
        ][i % 4]
        
        st.markdown(f"""
        <div style="
            background: {gradient};
            padding: 1.5rem;
            border-radius: 12px;
            color: white;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border-left: 5px solid rgba(255,255,255,0.3);
        ">
            <h4 style="margin: 0 0 0.5rem 0; display: flex; align-items: center;">
                <span style="margin-right: 0.5rem;">💡</span> Insight {i+1}
            </h4>
            <p style="margin: 0; font-size: 1rem; line-height: 1.5;">{insight}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Content analysis insights
    for i, insight in enumerate(insights['content_analysis']):
        gradient = [
            "linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%)",
            "linear-gradient(135deg, #a8edea 0%, #fed6e3 100%)",
            "linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%)"
        ][i % 3]
        
        st.markdown(f"""
        <div style="
            background: {gradient};
            padding: 1.5rem;
            border-radius: 12px;
            color: #333;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border-left: 5px solid #667eea;
        ">
            <h4 style="margin: 0 0 0.5rem 0; display: flex; align-items: center; color: #333;">
                <span style="margin-right: 0.5rem;">📊</span> Content Analysis
            </h4>
            <p style="margin: 0; font-size: 1rem; line-height: 1.5;">{insight}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced recommendations section
    st.markdown("### 📋 Actionable Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
            padding: 1.5rem;
            border-radius: 15px;
            margin-bottom: 1rem;
        ">
            <h3 style="margin: 0 0 1rem 0; color: white; text-align: center;">✅ Do More Of</h3>
        </div>
        """, unsafe_allow_html=True)
        
        for i, rec in enumerate(insights['positive_recommendations']):
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #a8e6cf 0%, #dcedc1 100%);
                padding: 1rem;
                border-radius: 10px;
                margin: 0.5rem 0;
                border-left: 4px solid #56ab2f;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            ">
                <p style="margin: 0; color: #2d5016; font-weight: 500;">• {rec}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #ff6b6b 0%, #ffa726 100%);
            padding: 1.5rem;
            border-radius: 15px;
            margin-bottom: 1rem;
        ">
            <h3 style="margin: 0 0 1rem 0; color: white; text-align: center;">⚠️ Consider Avoiding</h3>
        </div>
        """, unsafe_allow_html=True)
        
        for i, rec in enumerate(insights['negative_recommendations']):
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #ffcccb 0%, #ffe4e1 100%);
                padding: 1rem;
                border-radius: 10px;
                margin: 0.5rem 0;
                border-left: 4px solid #ff6b6b;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            ">
                <p style="margin: 0; color: #8b0000; font-weight: 500;">• {rec}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Enhanced strategic recommendations
    st.markdown("### 🎯 Strategic Action Plan")
    
    strategies = insights_generator.generate_strategies(df)
    
    for i, strategy in enumerate(strategies):
        gradient = [
            "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
            "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)",
            "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)",
            "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)"
        ][i % 4]
        
        with st.expander(f"📋 {strategy['title']}", expanded=False):
            st.markdown(f"""
            <div style="
                background: {gradient};
                padding: 2rem;
                border-radius: 12px;
                color: white;
                margin: 1rem 0;
            ">
                <div style="margin-bottom: 1.5rem;">
                    <h4 style="margin: 0 0 0.5rem 0; display: flex; align-items: center;">
                        <span style="margin-right: 0.5rem;">🎯</span> Goal
                    </h4>
                    <p style="margin: 0; font-size: 1.1rem; opacity: 0.9;">{strategy['goal']}</p>
                </div>
                
                <div style="margin-bottom: 1.5rem;">
                    <h4 style="margin: 0 0 0.5rem 0; display: flex; align-items: center;">
                        <span style="margin-right: 0.5rem;">🚀</span> Action Plan
                    </h4>
                    <p style="margin: 0; font-size: 1.1rem; opacity: 0.9;">{strategy['action']}</p>
                </div>
                
                <div>
                    <h4 style="margin: 0 0 0.5rem 0; display: flex; align-items: center;">
                        <span style="margin-right: 0.5rem;">📈</span> Expected Outcome
                    </h4>
                    <p style="margin: 0; font-size: 1.1rem; opacity: 0.9;">{strategy['outcome']}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Enhanced report generation section
    st.markdown("### 📄 Generate Comprehensive Report")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 15px;
            color: white;
            text-align: center;
            margin: 1rem 0;
        ">
            <h4 style="margin: 0 0 1rem 0;">📊 Professional Analysis Report</h4>
            <p style="margin: 0; opacity: 0.9;">Download a comprehensive report with all insights, recommendations, and data analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Generate Report", type="primary", use_container_width=True):
            with st.spinner("Generating comprehensive report..."):
                time.sleep(1)  # Brief pause for UX
                report_text = insights_generator.generate_report(df, insights)
                
                st.balloons()
                st.success("Report generated successfully!")
                
                st.download_button(
                    label="📥 Download Full Report",
                    data=report_text,
                    file_name=f"sentiment_analysis_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
                
                # Enhanced report preview
                with st.expander("📖 Report Preview", expanded=True):
                    st.markdown("""
                    <div style="
                        background: #f8f9fa;
                        padding: 1.5rem;
                        border-radius: 10px;
                        border: 1px solid #dee2e6;
                        font-family: monospace;
                        max-height: 400px;
                        overflow-y: auto;
                    ">
                    """, unsafe_allow_html=True)
                    st.text(report_text)
                    st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()