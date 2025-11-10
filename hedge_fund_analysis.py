#!/usr/bin/env python3
"""
Hedge Fund Letter Linguistic Analysis
Performs sentiment analysis, overconfidence detection, and correlation analysis
on processed hedge fund investor letters.
"""

import pandas as pd
import numpy as np
import re
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# 1. DATA LOADING AND PREPARATION

def load_hedge_fund_data(filepath="output/hedge_fund_letters_r_ready_20251109_235818.csv"):
    """
    Load and prepare hedge fund letter data for analysis
    """
    print("Loading hedge fund letter data...")

    if not pd.io.common.file_exists(filepath):
        print(f"Data file not found: {filepath}")
        # Try to find any CSV file in output directory
        import glob
        csv_files = glob.glob("output/*.csv")
        if csv_files:
            filepath = csv_files[0]
            print(f"Using: {filepath}")
        else:
            raise FileNotFoundError("No CSV files found in output directory")

    # Read the data
    df = pd.read_csv(filepath, encoding='utf-8')

    # Data cleaning and preparation
    df = df.copy()

    # Convert date columns
    df['letter_date'] = pd.to_datetime(df['letter_date'], errors='coerce')

    # Clean text columns and handle missing values
    df['clean_body_text'] = df['clean_body_text'].fillna('').astype(str)
    df['hedge_clause_text'] = df['hedge_clause_text'].fillna('').astype(str)

    # Convert performance to numeric
    df['reported_fund_return'] = pd.to_numeric(df['reported_fund_return'], errors='coerce')
    df['sp500_alpha'] = pd.to_numeric(df['sp500_alpha'], errors='coerce')
    df['russell2000_alpha'] = pd.to_numeric(df['russell2000_alpha'], errors='coerce')

    # Create text length metrics
    df['body_text_length'] = df['clean_body_text'].str.len()
    df['hedge_text_length'] = df['hedge_clause_text'].str.len()
    df['total_text_length'] = df['body_text_length'] + df['hedge_text_length']

    # Remove rows with no text content
    df = df[df['body_text_length'] > 0].copy()

    print(f"Loaded {len(df)} hedge fund letters")
    print(f"Managers: {df['manager'].unique().tolist()}")
    print(f"Date range: {df['year'].min()} - {df['year'].max()}")

    return df


# 2. TEXT PREPROCESSING FUNCTIONS

def preprocess_text(text):
    """
    Preprocess text for analysis
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove numbers and punctuation (but keep spaces)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)

    # Remove extra whitespace
    text = ' '.join(text.split())

    return text

def tokenize_and_clean(text):
    """
    Tokenize text and remove stop words
    """
    if not isinstance(text, str) or not text.strip():
        return []

    # Preprocess
    text = preprocess_text(text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stop words and short words
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]

    return tokens


# 3. SENTIMENT ANALYSIS

def analyze_sentiment(data):
    """
    Perform comprehensive sentiment analysis using TextBlob
    """
    print("Performing sentiment analysis...")

    sentiment_results = []

    for idx, row in data.iterrows():
        text = row['clean_body_text']

        if not isinstance(text, str) or not text.strip():
            sentiment_results.append({
                'id': row['id'],
                'sentiment_score': 0,
                'sentiment_polarity': 0,
                'sentiment_subjectivity': 0,
                'sentiment_category': 'Neutral'
            })
            continue

        # Use TextBlob for sentiment analysis
        blob = TextBlob(text)

        # Overall sentiment
        sentiment_score = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Categorize sentiment
        if sentiment_score > 0.1:
            category = 'Positive'
        elif sentiment_score < -0.1:
            category = 'Negative'
        else:
            category = 'Neutral'

        sentiment_results.append({
            'id': row['id'],
            'sentiment_score': sentiment_score,
            'sentiment_polarity': sentiment_score,
            'sentiment_subjectivity': subjectivity,
            'sentiment_category': category
        })

    sentiment_df = pd.DataFrame(sentiment_results)

    # Add manager and year info
    sentiment_df = sentiment_df.merge(
        data[['id', 'manager', 'fund_name', 'year', 'quarter']],
        on='id'
    )

    print("Sentiment analysis complete")
    return sentiment_df


# 4. OVERCONFIDENCE DETECTION

def detect_overconfidence(data):
    """
    Detect overconfidence indicators in the text
    """
    print("Detecting overconfidence indicators...")

    # Overconfidence keywords and phrases
    overconfidence_indicators = [
        "certain", "guaranteed", "definitely", "absolutely", "undoubtedly",
        "confident", "sure", "definite", "clearly", "obviously",
        "will definitely", "will certainly", "no doubt", "without question",
        "assuredly", "positively", "surely", "unquestionably"
    ]

    # Risk understatement indicators
    risk_understatement = [
        "minimal risk", "low risk", "no risk", "very low risk",
        "manageable risk", "acceptable risk", "controlled risk"
    ]

    # Over-optimism indicators
    optimism_indicators = [
        "best ever", "record breaking", "unprecedented", "exceptional",
        "outstanding", "remarkable", "phenomenal", "extraordinary"
    ]

    overconfidence_results = []

    for idx, row in data.iterrows():
        text = row['clean_body_text'].lower()

        if not isinstance(text, str) or not text.strip():
            overconfidence_results.append({
                'id': row['id'],
                'overconfidence_count': 0,
                'risk_under_count': 0,
                'optimism_count': 0,
                'overconfidence_rate': 0,
                'optimism_rate': 0,
                'overconfidence_score': 0
            })
            continue

        # Count overconfidence indicators
        overconfidence_count = sum(text.count(indicator) for indicator in overconfidence_indicators)

        # Count risk understatement
        risk_under_count = sum(text.count(indicator) for indicator in risk_understatement)

        # Count optimism indicators
        optimism_count = sum(text.count(indicator) for indicator in optimism_indicators)

        # Calculate word count
        words = tokenize_and_clean(text)
        word_count = len(words)

        # Calculate rates per 1000 words
        if word_count > 0:
            overconfidence_rate = (overconfidence_count / word_count) * 1000
            optimism_rate = (optimism_count / word_count) * 1000
        else:
            overconfidence_rate = 0
            optimism_rate = 0

        # Create composite overconfidence score
        overconfidence_score = (overconfidence_rate + optimism_rate) / 2

        overconfidence_results.append({
            'id': row['id'],
            'overconfidence_count': overconfidence_count,
            'risk_under_count': risk_under_count,
            'optimism_count': optimism_count,
            'overconfidence_rate': overconfidence_rate,
            'optimism_rate': optimism_rate,
            'overconfidence_score': overconfidence_score
        })

    overconfidence_df = pd.DataFrame(overconfidence_results)

    # Add manager and year info
    overconfidence_df = overconfidence_df.merge(
        data[['id', 'manager', 'fund_name', 'year', 'quarter']],
        on='id'
    )

    print("Overconfidence detection complete")
    return overconfidence_df


# 5. LINGUISTIC FEATURES EXTRACTION

def extract_linguistic_features(data):
    """
    Extract various linguistic features from the text
    """
    print("Extracting linguistic features...")

    linguistic_results = []

    for idx, row in data.iterrows():
        text = row['clean_body_text']

        if not isinstance(text, str) or not text.strip():
            linguistic_results.append({
                'id': row['id'],
                'word_count': 0,
                'sentence_count': 0,
                'avg_words_per_sentence': 0,
                'complex_word_rate': 0,
                'certainty_rate': 0,
                'hedging_rate': 0,
                'self_ref_rate': 0,
                'forward_rate': 0
            })
            continue

        text_lower = text.lower()

        # Basic text statistics
        words = tokenize_and_clean(text)
        word_count = len(words)

        sentences = sent_tokenize(text)
        sentence_count = len(sentences)

        avg_words_per_sentence = word_count / max(sentence_count, 1)

        # Complexity indicators (words with 7+ characters)
        long_words = [word for word in words if len(word) >= 7]
        complex_word_rate = len(long_words) / max(word_count, 1)

        # Certainty language
        certainty_words = ["always", "never", "sure", "definite", "certain", "clear", "obvious"]
        certainty_count = sum(text_lower.count(word) for word in certainty_words)
        certainty_rate = certainty_count / max(word_count, 1)

        # Hedging language
        hedging_words = ["may", "might", "could", "possibly", "perhaps", "maybe", "tend", "appear", "seem"]
        hedging_count = sum(text_lower.count(word) for word in hedging_words)
        hedging_rate = hedging_count / max(word_count, 1)

        # Self-references
        self_words = ["we", "our", "us", "i", "me", "my"]
        self_count = sum(text_lower.count(word) for word in self_words)
        self_ref_rate = self_count / max(word_count, 1)

        # Forward-looking statements
        forward_words = ["expect", "anticipate", "believe", "think", "hope", "plan", "will", "shall"]
        forward_count = sum(text_lower.count(word) for word in forward_words)
        forward_rate = forward_count / max(word_count, 1)

        linguistic_results.append({
            'id': row['id'],
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_words_per_sentence': avg_words_per_sentence,
            'complex_word_rate': complex_word_rate,
            'certainty_rate': certainty_rate,
            'hedging_rate': hedging_rate,
            'self_ref_rate': self_ref_rate,
            'forward_rate': forward_rate
        })

    linguistic_df = pd.DataFrame(linguistic_results)

    # Add manager and year info
    linguistic_df = linguistic_df.merge(
        data[['id', 'manager', 'fund_name', 'year', 'quarter']],
        on='id'
    )

    print("Linguistic feature extraction complete")
    return linguistic_df

# ==============================================================================
# 6. CORRELATION ANALYSIS
# ==============================================================================

def analyze_correlations(sentiment_data, overconfidence_data, linguistic_data, performance_data):
    """
    Analyze correlations between linguistic features and performance
    """
    print("Analyzing correlations between language and performance...")

    # Merge all linguistic data
    linguistic_combined = sentiment_data.merge(
        overconfidence_data, on=['id', 'manager', 'fund_name', 'year', 'quarter']
    ).merge(
        linguistic_data, on=['id', 'manager', 'fund_name', 'year', 'quarter']
    ).merge(
        performance_data[['id', 'sp500_alpha', 'russell2000_alpha']], on='id'
    )

    # Select numeric columns for correlation
    numeric_cols = linguistic_combined.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col not in ['id', 'year', 'quarter']]

    # Calculate correlation matrix
    cor_matrix = linguistic_combined[numeric_cols].corr()

    # Key correlations with performance
    alpha_correlations = pd.DataFrame({
        'feature': cor_matrix.index,
        'sp500_alpha_corr': cor_matrix['sp500_alpha'],
        'russell_alpha_corr': cor_matrix['russell2000_alpha']
    }).sort_values('sp500_alpha_corr', key=abs, ascending=False)

    # Create correlation heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(cor_matrix, dtype=bool))
    sns.heatmap(cor_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.title('Correlations: Linguistic Features vs Performance')
    plt.tight_layout()
    plt.savefig('output/correlation_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Correlation analysis complete")
    return {
        'correlation_matrix': cor_matrix,
        'alpha_correlations': alpha_correlations,
        'linguistic_combined': linguistic_combined
    }


# 7. TIME-SERIES ANALYSIS

def analyze_time_series(sentiment_data, overconfidence_data, performance_data):
    """
    Analyze linguistic changes over time
    """
    print("Performing time-series analysis...")

    # Prepare time series data
    time_series_data = sentiment_data.merge(
        overconfidence_data, on=['id', 'manager', 'fund_name', 'year', 'quarter']
    ).merge(
        performance_data[['id', 'sp500_alpha', 'russell2000_alpha', 'letter_date']], on='id'
    ).copy()

    # Create quarter dates for time series
    time_series_data['quarter_date'] = pd.to_datetime(
        time_series_data.apply(
            lambda row: f"{row['year']}-{row['quarter']*3:02d}-01", axis=1
        )
    )

    time_series_data = time_series_data.sort_values('quarter_date')

    # Time series plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Sentiment over time by manager
    for manager in time_series_data['manager'].unique():
        manager_data = time_series_data[time_series_data['manager'] == manager]
        axes[0, 0].plot(manager_data['quarter_date'], manager_data['sentiment_score'],
                       label=manager, marker='o', alpha=0.7)

    axes[0, 0].set_title('Sentiment Score Over Time')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Sentiment Score')
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Overconfidence over time by manager
    for manager in time_series_data['manager'].unique():
        manager_data = time_series_data[time_series_data['manager'] == manager]
        axes[0, 1].plot(manager_data['quarter_date'], manager_data['overconfidence_score'],
                       label=manager, marker='o', alpha=0.7)

    axes[0, 1].set_title('Overconfidence Score Over Time')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Overconfidence Score')
    axes[0, 1].legend()
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Performance vs Sentiment scatter
    scatter = axes[1, 0].scatter(
        time_series_data['sentiment_score'],
        time_series_data['sp500_alpha'],
        c=time_series_data['overconfidence_score'],
        cmap='viridis',
        alpha=0.7,
        s=time_series_data['overconfidence_score'] * 50 + 20
    )
    axes[1, 0].set_title('Performance vs Sentiment\\n(bubble size = overconfidence)')
    axes[1, 0].set_xlabel('Sentiment Score')
    axes[1, 0].set_ylabel('S&P 500 Alpha')
    plt.colorbar(scatter, ax=axes[1, 0], label='Overconfidence Score')

    # Performance vs Overconfidence scatter
    scatter2 = axes[1, 1].scatter(
        time_series_data['overconfidence_score'],
        time_series_data['sp500_alpha'],
        c=time_series_data['sentiment_score'],
        cmap='RdYlBu',
        alpha=0.7
    )
    axes[1, 1].set_title('Performance vs Overconfidence\\n(color = sentiment)')
    axes[1, 1].set_xlabel('Overconfidence Score')
    axes[1, 1].set_ylabel('S&P 500 Alpha')
    plt.colorbar(scatter2, ax=axes[1, 1], label='Sentiment Score')

    plt.tight_layout()
    plt.savefig('output/time_series_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Time-series analysis complete")
    return time_series_data


# 8. WORD FREQUENCY ANALYSIS

def analyze_word_frequencies(data):
    """
    Analyze word frequencies for different managers
    """
    print("Analyzing word frequencies...")

    # Collect all words by manager
    manager_words = {}

    for manager in data['manager'].unique():
        manager_data = data[data['manager'] == manager]
        all_text = ' '.join(manager_data['clean_body_text'].fillna(''))

        words = tokenize_and_clean(all_text)
        word_freq = Counter(words)

        # Get top 20 words
        manager_words[manager] = dict(word_freq.most_common(20))

    # Create word frequency plot
    managers = list(manager_words.keys())
    n_managers = len(managers)

    if n_managers > 0:
        fig, axes = plt.subplots(n_managers, 1, figsize=(12, 6*n_managers))

        if n_managers == 1:
            axes = [axes]

        for i, manager in enumerate(managers):
            words = list(manager_words[manager].keys())
            counts = list(manager_words[manager].values())

            bars = axes[i].barh(range(len(words)), counts)
            axes[i].set_yticks(range(len(words)))
            axes[i].set_yticklabels(words)
            axes[i].set_title(f'Most Common Words: {manager}')
            axes[i].set_xlabel('Frequency')

            # Add value labels
            for j, bar in enumerate(bars):
                width = bar.get_width()
                axes[i].text(width + 0.1, bar.get_y() + bar.get_height()/2,
                           f'{int(width)}', ha='left', va='center')

        plt.tight_layout()
        plt.savefig('output/word_frequency_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()

    print("Word frequency analysis complete")
    return manager_words


# 9. MAIN ANALYSIS FUNCTION

def run_complete_analysis(data_file=None):
    """
    Run the complete linguistic analysis pipeline
    """
    print("=" * 60)
    print("HEDGE FUND LETTER LINGUISTIC ANALYSIS")
    print("=" * 60)

    # Create output directory
    import os
    os.makedirs('output', exist_ok=True)

    # Load and prepare data
    print("\\n1. Loading data...")
    if data_file:
        hedge_data = load_hedge_fund_data(data_file)
    else:
        hedge_data = load_hedge_fund_data()

    # Perform analyses
    print("\\n2. Analyzing sentiment...")
    sentiment_results = analyze_sentiment(hedge_data)

    print("\\n3. Detecting overconfidence...")
    overconfidence_results = detect_overconfidence(hedge_data)

    print("\\n4. Extracting linguistic features...")
    linguistic_results = extract_linguistic_features(hedge_data)

    print("\\n5. Analyzing correlations...")
    correlation_results = analyze_correlations(
        sentiment_results, overconfidence_results,
        linguistic_results, hedge_data
    )

    print("\\n6. Performing time-series analysis...")
    time_series_results = analyze_time_series(
        sentiment_results, overconfidence_results, hedge_data
    )

    print("\\n7. Analyzing word frequencies...")
    word_freq_results = analyze_word_frequencies(hedge_data)

    # Save comprehensive results
    print("\\n8. Saving results...")

    # Combined results dataset
    final_results = sentiment_results.merge(
        overconfidence_results, on=['id', 'manager', 'fund_name', 'year', 'quarter']
    ).merge(
        linguistic_results, on=['id', 'manager', 'fund_name', 'year', 'quarter']
    ).merge(
        hedge_data[['id', 'sp500_alpha', 'russell2000_alpha', 'letter_date']],
        on='id'
    )

    final_results.to_csv('output/comprehensive_analysis_results.csv', index=False)

    # Key findings summary
    summary_stats = {
        'total_letters': len(hedge_data),
        'managers': hedge_data['manager'].unique().tolist(),
        'date_range': [hedge_data['year'].min(), hedge_data['year'].max()],
        'avg_sentiment': sentiment_results['sentiment_score'].mean(),
        'avg_overconfidence': overconfidence_results['overconfidence_score'].mean(),
        'top_correlations': correlation_results['alpha_correlations'].head(5).to_dict('records')
    }

    # Save summary
    import json
    with open('output/analysis_summary.json', 'w') as f:
        json.dump(summary_stats, f, indent=2, default=str)

    # Print summary
    print("\\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Total letters analyzed: {summary_stats['total_letters']}")
    print(f"Managers: {', '.join(summary_stats['managers'])}")
    print(f"Date range: {summary_stats['date_range'][0]} - {summary_stats['date_range'][1]}")
    print(".3f")
    print(".3f")

    print("\\nKey findings:")
    print("Top 5 features correlated with S&P 500 alpha:")
    for i, corr in enumerate(summary_stats['top_correlations'], 1):
        print(".3f")

    print("\\nFiles created in 'output/' directory:")
    print("- comprehensive_analysis_results.csv (complete dataset)")
    print("- correlation_analysis.png (correlation heatmap)")
    print("- time_series_analysis.png (time series plots)")
    print("- word_frequency_analysis.png (word frequencies)")
    print("- analysis_summary.json (summary statistics)")

    return {
        'data': final_results,
        'summary': summary_stats,
        'correlations': correlation_results,
        'time_series': time_series_results,
        'word_frequencies': word_freq_results
    }


# RUN ANALYSIS

if __name__ == "__main__":
    try:
        results = run_complete_analysis()
        print("\\n[SUCCESS] Analysis completed successfully!")
    except Exception as e:
        print(f"\\n[ERROR] Error during analysis: {e}")
        import traceback
        traceback.print_exc()
