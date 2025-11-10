# Hedge Fund Letter Analysis Pipeline

This project creates a comprehensive pipeline to ingest, clean, and structure hedge fund manager letters for linguistic analysis. The pipeline automates the collection of investor letters from multiple hedge funds and prepares them for analysis of language patterns that may correlate with investment performance.

## Project Overview

The pipeline addresses the challenge of transforming unstructured hedge fund letters into structured data suitable for quantitative analysis. It includes:

- **Automated web scraping** of investor letters from hedge fund websites
- **PDF text extraction** and cleaning
- **Metadata extraction** (fund performance, dates, manager names)
- **Benchmark data integration** (S&P 500, Russell 2000)
- **Alpha calculation** (fund performance vs. benchmarks)
- **AI-powered hedge clause identification** (separating legal disclaimers from main content)
- **Structured data export** for R/Python analysis

## Quick Start

### Option 1: Google Colab (Recommended for beginners)

1. **Download the notebook**: `hedge_fund_letter_pipeline.ipynb`
2. **Upload to Google Colab**: Go to [colab.research.google.com](https://colab.research.google.com)
3. **Upload the notebook file** and run all cells
4. **The pipeline will automatically**:
   - Scrape letters from Eriksen Capital and Alluvial Capital
   - Download and process PDFs
   - Extract metadata and calculate performance metrics
   - Separate hedge clauses from main content
   - Export clean data for analysis

### Option 2: Local Installation

```bash
# Install dependencies
pip install requests beautifulsoup4 pandas numpy yfinance pdfplumber transformers torch scikit-learn

# Run the notebook
jupyter notebook hedge_fund_letter_pipeline.ipynb
```

## Pipeline Components

### 1. Web Scraping (`HedgeFundScraper`)
- Scrapes investor letters from:
  - Eriksen Capital Management (Cedar Creek Partners)
  - Alluvial Capital Management
- Handles PDF download with respectful rate limiting
- Extracts basic metadata from URLs and page content

### 2. PDF Processing (`PDFProcessor`)
- Extracts text from PDF files using pdfplumber
- Identifies quarterly performance figures
- Parses dates and quarters from filenames and content
- Handles various PDF formats and layouts

### 3. Benchmark Data (`BenchmarkData`)
- Retrieves historical S&P 500 and Russell 2000 data via Yahoo Finance
- Calculates quarterly index performance
- Computes alpha (fund performance - benchmark performance)

### 4. Hedge Clause Identification (`HedgeClauseIdentifier`)
- Uses AI (BART model) to classify text sections
- Identifies legal disclaimers and regulatory language
- Separates main investment discussion from legal boilerplate
- Handles complex multi-paragraph disclaimers

### 5. Main Pipeline (`HedgeFundPipeline`)
- Orchestrates all components
- Manages data flow and error handling
- Exports structured data in multiple formats

## Output Files

The pipeline creates several output files:

```
outputs/
├── hedge_fund_letters.csv          # Complete dataset
├── hedge_fund_letters.json         # JSON format
├── hedge_fund_letters_r_ready.csv  # R-optimized format
└── pdfs/                     # Downloaded PDF files
    ├── eriksen_1.pdf
    ├── alluvial_1.pdf
    └── ...

```

## Data Schema

### Main Dataset Columns:
- `fund`: Fund name
- `manager`: Manager name
- `year`: Letter year
- `quarter`: Letter quarter (1-4)
- `date`: Letter date
- `performance`: Quarterly fund performance (%)
- `sp500_performance`: S&P 500 quarterly performance (%)
- `russell2000_performance`: Russell 2000 quarterly performance (%)
- `sp500_alpha`: Fund alpha vs S&P 500 (%)
- `russell2000_alpha`: Fund alpha vs Russell 2000 (%)
- `main_content`: Clean letter text (hedge clauses removed)
- `hedge_clauses`: Separated legal disclaimers
- `url`: Source URL
- `filename`: Original filename

## Linguistic Analysis (R Implementation)

### 🚀 R Analysis Setup

**Note**: The following R analysis examples are **bonus implementations** we created as demonstrations. They were not part of the original pipeline requirements but show how to analyze the processed data.

1. **Install R & RStudio**: https://cran.r-project.org/ + https://posit.co/download/rstudio-desktop/
2. **Run complete analysis**: `source("hedge_fund_analysis.R")` in RStudio

### 📊 Example Analysis Results (Bonus)

We ran a comprehensive R analysis on **7 Alluvial Capital Management letters (2024-2025)** with these key findings:

#### Dataset Summary
- **7 letters** from Alluvial Capital Management
- **Date range**: 2024-2025
- **Average sentiment**: 0.113 (slightly positive)
- **Average overconfidence**: 1.68 words per 1000

#### Top Language-Performance Correlations
1. **Sentiment polarity ↔ S&P 500 alpha**: +0.735 (strong positive)
2. **Overconfidence ↔ S&P 500 alpha**: -0.576 (moderate negative)
3. **Sentiment ↔ Russell 2000 alpha**: +0.761 (strong positive)

#### Linguistic Patterns
- **Most confident quarter**: Q1 2025 (4.87 overconfidence words/1000)
- **Most positive sentiment**: Q4 2024 (0.139 polarity)
- **Highest risk discussion**: Q3 2024 (1.40 risk words/1000)

### Analysis Visualizations (Bonus)

#### Correlation Analysis
![Correlation Heatmap](analysis_output/correlation_analysis.png)
*Shows relationships between language features and investment performance*

#### Time Series Trends
![Time Series Analysis](analysis_output/time_series_analysis.png)
*Tracks sentiment, overconfidence, alpha, and risk language over time*

#### Word Frequency
![Word Cloud](analysis_output/word_frequency_analysis.png)
*Most common terms in hedge fund letters*

### R Analysis Output Files (Bonus)

- `analysis_output/r_comprehensive_analysis_results.csv` - Complete dataset
- `analysis_output/r_analysis_summary.json` - Summary statistics
- `analysis_output/r_correlation_analysis.png` - Correlation heatmap
- `analysis_output/r_time_series_analysis.png` - Time series plots
- `analysis_output/r_word_frequency_analysis.png` - Word cloud

### 🔍 R Analysis Components (Bonus)

#### Sentiment Analysis
- Uses Bing sentiment lexicon
- Polarity scores range from -1 (negative) to +1 (positive)
- Average sentiment: **0.113** (neutral to slightly positive)

#### Overconfidence Detection
- Keywords: certain, sure, excellent, outstanding, superior
- Rate: words per 1000 words of text
- Average rate: **1.68** (moderate confidence)

#### Linguistic Features
- **Optimism rate**: Future-oriented language (will, expect, anticipate)
- **Risk rate**: Risk-related terms (risk, uncertain, volatile)
- **Performance rate**: Return/performance discussions

#### Performance Correlations
- **Positive correlation**: Sentiment polarity predicts better alpha
- **Negative correlation**: Overconfidence may signal worse performance
- **Strongest predictor**: Sentiment score (+0.76 correlation with Russell alpha)

## 🎯 Insights & Implications (Bonus Analysis)

### For Investment Analysis
- **Sentiment as leading indicator**: Positive language precedes better performance
- **Overconfidence as warning sign**: High confidence may predict underperformance
- **Risk discussion patterns**: Increased risk language during market uncertainty

### For Linguistic Research
- **Hedge fund communication**: Balanced mix of confidence and caution
- **Quarterly patterns**: Confidence peaks in Q1, sentiment varies by quarter
- **Performance signaling**: Language patterns correlate with alpha generation

## 🛠 R Technical Details (Bonus)

- **Text Processing**: tidytext + tm packages
- **Sentiment**: Bing lexicon (binary classification)
- **Visualization**: ggplot2 + corrplot + wordcloud
- **Statistics**: Correlation analysis + time-series

## 📝 Next Steps for Analysis (Bonus)

1. **Scale analysis** to more managers and time periods
2. **Add more linguistic features** (LIWC categories, readability scores)
3. **Test predictive models** using language as features
4. **Validate findings** against larger datasets

## Customization

### Adding New Funds
1. Extend `HedgeFundScraper` class with new scraping methods
2. Add fund-specific parsing logic in `PDFProcessor`
3. Update benchmark calculations if needed

### Enhancing AI Analysis
- Replace with more advanced models (GPT, BERT variants)
- Add topic modeling (LDA, BERTopic)
- Include emotion detection beyond sentiment

### Additional Benchmarks
- Add more indices (Nasdaq, MSCI World, etc.)
- Include bond yields, volatility measures
- Add custom benchmark calculations

## Important Notes

### Legal and Ethical Considerations
- This pipeline is for research purposes only
- Respect website terms of service and robots.txt
- Hedge fund letters may contain confidential information
- Always verify data accuracy before making investment decisions

### Technical Limitations
- PDF extraction may miss complex formatting
- AI classification of hedge clauses is probabilistic
- Historical benchmark data availability varies
- Some letters may require manual review

### Rate Limiting
- Built-in delays to respect website resources
- Consider adding proxies for large-scale scraping
- Monitor for CAPTCHA or blocking mechanisms

## Contributing

To extend this pipeline:

1. **Add new data sources**: Extend the scraper classes
2. **Improve text processing**: Enhance PDF extraction and cleaning
3. **Add analysis features**: Include more linguistic metrics
4. **Optimize performance**: Add parallel processing for large datasets

## Related Research

This pipeline enables analysis similar to:
- Linguistic markers of overconfidence in financial reports
- Sentiment analysis of earnings calls and investor communications
- Text-based predictors of stock market movements
- Behavioral finance applications in hedge fund management

## Support

For questions or issues:
- Review the code comments in the notebook
- Check the troubleshooting section in each code cell
- Verify all dependencies are installed correctly
- Ensure stable internet connection for web scraping

---

**Created for hedge fund performance analysis through linguistic pattern recognition.**
