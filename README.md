# Sentimental Analysis Suite

A comprehensive toolkit for social media sentiment analysis, featuring interactive visualizations and AI-powered insights.

## Structure

- `SocialSentinel/`: Main app folder
  - `app.py`: Streamlit web application
  - `utils/`: Data processing, sentiment analysis, visualization, and insights modules
  - `.streamlit/`: Streamlit configuration
  - `pyproject.toml`: Python dependencies

## Features

- Upload and preprocess social media datasets
- VADER-based sentiment analysis
- Interactive charts (Plotly)
- Actionable insights and recommendations
- Downloadable analysis reports

## Getting Started

1. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
   Or use `pyproject.toml` with your preferred tool.

2. Run the app:
   ```sh
   streamlit run SocialSentinel/app.py
   ```

3. Open your browser at [http://localhost:5000](http://localhost:5000) (or configured port).

## Requirements

- Python 3.11+
- See dependencies in `pyproject.toml`
