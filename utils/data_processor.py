import pandas as pd
import numpy as np
from datetime import datetime
import re

class DataProcessor:
    """Handles data preprocessing for social media datasets."""
    
    def __init__(self):
        self.preprocessing_log = []
    
    def preprocess_data(self, df):
        """
        Comprehensive data preprocessing pipeline.
        
        Args:
            df (pd.DataFrame): Raw input dataframe
            
        Returns:
            pd.DataFrame: Processed dataframe
        """
        df_processed = df.copy()
        self.preprocessing_log = []
        
        # Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Handle outliers
        df_processed = self._handle_outliers(df_processed)
        
        # Convert date columns
        df_processed = self._convert_date_columns(df_processed)
        
        # Clean text columns
        df_processed = self._clean_text_columns(df_processed)
        
        # Remove low variance columns
        df_processed = self._remove_low_variance_columns(df_processed)
        
        return df_processed
    
    def _handle_missing_values(self, df):
        """Handle missing values in the dataset."""
        initial_missing = df.isnull().sum().sum()
        
        # For numeric columns, fill with median
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                self.preprocessing_log.append(f"Filled missing values in '{col}' with median: {median_val}")
        
        # For categorical columns, fill with mode
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
                df[col].fillna(mode_val, inplace=True)
                self.preprocessing_log.append(f"Filled missing values in '{col}' with mode: {mode_val}")
        
        # Drop rows where all values are missing
        df = df.dropna(how='all')
        
        final_missing = df.isnull().sum().sum()
        self.preprocessing_log.append(f"Missing values reduced from {initial_missing} to {final_missing}")
        
        return df
    
    def _handle_outliers(self, df):
        """Handle outliers using IQR method for numeric columns."""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if len(df[col].unique()) > 10:  # Only for columns with sufficient variety
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers_count = len(df[(df[col] < lower_bound) | (df[col] > upper_bound)])
                
                if outliers_count > 0:
                    # Cap outliers instead of removing them
                    df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
                    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
                    self.preprocessing_log.append(f"Capped {outliers_count} outliers in '{col}'")
        
        return df
    
    def _convert_date_columns(self, df):
        """Convert potential date columns to datetime format."""
        potential_date_columns = []
        
        # Check for columns that might contain dates
        for col in df.columns:
            if df[col].dtype == 'object':
                # Sample a few non-null values to check if they're dates
                sample_values = df[col].dropna().head(10)
                
                for value in sample_values:
                    if self._is_date_string(str(value)):
                        potential_date_columns.append(col)
                        break
        
        # Convert identified date columns
        for col in potential_date_columns:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                self.preprocessing_log.append(f"Converted '{col}' to datetime format")
            except Exception as e:
                self.preprocessing_log.append(f"Failed to convert '{col}' to datetime: {str(e)}")
        
        return df
    
    def _is_date_string(self, text):
        """Check if a string could be a date."""
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
            r'\d{4}/\d{2}/\d{2}',  # YYYY/MM/DD
        ]
        
        for pattern in date_patterns:
            if re.search(pattern, text):
                return True
        
        # Check for common date words
        date_words = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                      'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
                      'monday', 'tuesday', 'wednesday', 'thursday',
                      'friday', 'saturday', 'sunday']
        
        text_lower = text.lower()
        for word in date_words:
            if word in text_lower:
                return True
        
        return False
    
    def _clean_text_columns(self, df):
        """Clean text columns by removing extra whitespace and special characters."""
        text_columns = df.select_dtypes(include=['object']).columns
        
        for col in text_columns:
            if df[col].dtype == 'object':  # Skip datetime columns
                # Remove extra whitespace
                df[col] = df[col].astype(str).str.strip()
                
                # Remove empty strings
                df[col] = df[col].replace('', pd.NA)
                
                self.preprocessing_log.append(f"Cleaned text in column '{col}'")
        
        return df
    
    def _remove_low_variance_columns(self, df):
        """Remove columns with very low variance (mostly constant values)."""
        columns_to_remove = []
        
        for col in df.columns:
            if df[col].dtype in ['object']:
                # For categorical columns, check if 95% of values are the same
                value_counts = df[col].value_counts()
                if len(value_counts) > 0:
                    most_common_ratio = value_counts.iloc[0] / len(df)
                    if most_common_ratio > 0.95:
                        columns_to_remove.append(col)
            
            elif df[col].dtype in [np.number]:
                # For numeric columns, check variance
                if df[col].var() < 1e-6:
                    columns_to_remove.append(col)
        
        # Remove identified columns
        if columns_to_remove:
            df = df.drop(columns=columns_to_remove)
            self.preprocessing_log.append(f"Removed low variance columns: {columns_to_remove}")
        
        return df
    
    def get_preprocessing_summary(self):
        """Return a summary of preprocessing steps performed."""
        return self.preprocessing_log
