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
        ```
        """)
    
    # Who uses this app section
    st.subheader("👥 Who Uses This App?")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **📱 Social Media Managers**
        - Track brand sentiment
        - Monitor engagement
        - Plan content strategy
        """)
    
    with col2:
        st.markdown("""
        **🌟 Influencers**
        - Analyze audience reactions
        - Optimize content topics
        - Improve engagement rates
        """)
    
    with col3:
        st.markdown("""
        **📊 Digital Marketers**
        - Campaign performance
        - Audience insights
        - ROI optimization
        """)
    
    with col4:
        st.markdown("""
        **✍️ Content Creators**
        - Content effectiveness
        - Audience preferences
        - Growth strategies
        """)

def show_upload_page():
    st.header("📁 Dataset Upload & Processing")
    
    # File upload section
    uploaded_file = st.file_uploader(
        "Choose a CSV file containing your social media data",
        type=['csv'],
        help="Upload a CSV file with columns containing text data (posts, comments, etc.)"
    )
    
    if uploaded_file is not None:
        try:
            # Load the data
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! Dataset contains {len(df)} rows and {len(df.columns)} columns.")
            
            # Show data preview
            st.subheader("📋 Data Preview")
            st.dataframe(df.head())
            
            # Data info
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Dataset Information:**")
                st.write(f"- Rows: {len(df)}")
                st.write(f"- Columns: {len(df.columns)}")
                st.write(f"- Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            with col2:
                st.write("**Missing Values:**")
                missing_data = df.isnull().sum()
                missing_data = missing_data[missing_data > 0]
                if len(missing_data) > 0:
                    for col, count in missing_data.items():
                        st.write(f"- {col}: {count} missing")
                else:
                    st.write("- No missing values detected")
            
            # Data preprocessing
            if st.button("🧹 Process Data", type="primary"):
                with st.spinner("Processing data..."):
                    processor = DataProcessor()
                    processed_df = processor.preprocess_data(df)
                    st.session_state.processed_data = processed_df
                    
                    # Show preprocessing log
                    st.success("✅ Data preprocessing completed!")
                    
                    st.subheader("🔄 Preprocessing Summary")
                    preprocessing_log = processor.get_preprocessing_summary()
                    for log_entry in preprocessing_log:
                        st.write(f"• {log_entry}")
                    
                    # Show processed data preview
                    st.subheader("📊 Processed Data Preview")
                    st.dataframe(processed_df.head())
        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            st.info("Please ensure your file is a valid CSV format.")
    
    # Column selection for sentiment analysis
    if st.session_state.processed_data is not None:
        st.subheader("🎯 Select Text Column for Analysis")
        
        df = st.session_state.processed_data
        text_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        if text_columns:
            selected_column = st.selectbox(
                "Choose the column containing text data (posts, comments, etc.):",
                options=text_columns,
                help="Select the column that contains the social media text you want to analyze"
            )
            
            if selected_column:
                st.session_state.selected_column = selected_column
                
                # Show sample text from selected column
                st.write("**Sample text from selected column:**")
                sample_texts = df[selected_column].dropna().head(3)
                for i, text in enumerate(sample_texts, 1):
                    st.write(f"{i}. {str(text)[:200]}{'...' if len(str(text)) > 200 else ''}")
                
                # Sentiment analysis button
                if st.button("🤖 Analyze Sentiment", type="primary"):
                    with st.spinner("Analyzing sentiment..."):
                        analyzer = SentimentAnalyzer()
                        sentiment_results = analyzer.analyze_sentiment(df, selected_column)
                        st.session_state.sentiment_results = sentiment_results
                        
                        st.success("✅ Sentiment analysis completed!")
                        
                        # Show basic results
                        summary = analyzer.get_sentiment_summary(sentiment_results)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Positive Posts", f"{summary['positive_count']}", f"{summary['positive_percentage']:.1f}%")
                        with col2:
                            st.metric("Neutral Posts", f"{summary['neutral_count']}", f"{summary['neutral_percentage']:.1f}%")
                        with col3:
                            st.metric("Negative Posts", f"{summary['negative_count']}", f"{summary['negative_percentage']:.1f}%")
        else:
            st.warning("⚠️ No text columns found in the processed data. Please upload a dataset with text columns.")

def show_analysis_page():
    st.header("📈 Sentiment Analysis & Visualizations")
    
    if st.session_state.sentiment_results is None:
        st.warning("⚠️ Please upload and analyze a dataset first in the 'Dataset Upload' tab.")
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
    st.header("💡 Insights & Recommendations")
    
    if st.session_state.sentiment_results is None:
        st.warning("⚠️ Please upload and analyze a dataset first in the 'Dataset Upload' tab.")
        return
    
    df = st.session_state.sentiment_results
    text_column = st.session_state.selected_column
    
    # Generate insights
    insights_generator = InsightsGenerator()
    insights = insights_generator.generate_insights(df, text_column)
    
    # Overview insights
    st.subheader("🔍 Key Insights")
    
    for insight in insights['overview']:
        st.info(insight)
    
    for insight in insights['content_analysis']:
        st.info(insight)
    
    # Recommendations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("✅ Do More Of:")
        for rec in insights['positive_recommendations']:
            st.success(f"• {rec}")
    
    with col2:
        st.subheader("⚠️ Consider Avoiding:")
        for rec in insights['negative_recommendations']:
            st.warning(f"• {rec}")
    
    # Strategic recommendations
    st.subheader("🎯 Strategic Recommendations")
    
    strategies = insights_generator.generate_strategies(df)
    
    for strategy in strategies:
        with st.expander(f"📋 {strategy['title']}"):
            st.write(f"**Goal:** {strategy['goal']}")
            st.write(f"**Action:** {strategy['action']}")
            st.write(f"**Expected Outcome:** {strategy['outcome']}")
    
    # Generate downloadable report
    st.subheader("📄 Download Report")
    
    if st.button("Generate Report", type="primary"):
        report_text = insights_generator.generate_report(df, insights)
        
        st.download_button(
            label="📥 Download Full Report",
            data=report_text,
            file_name=f"sentiment_analysis_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
        
        # Show report preview
        with st.expander("📖 Report Preview"):
            st.text(report_text)

if __name__ == "__main__":
    main()