#!/usr/bin/env Rscript

# ==============================================================================
# HEDGE FUND LETTER ANALYSIS - COMPLETE R SCRIPT
# ==============================================================================
#
# This script performs comprehensive linguistic analysis on hedge fund investor letters
# including sentiment analysis, overconfidence detection, correlation analysis,
# and time-series analysis.
#
# To run this script:
# 1. Open RStudio
# 2. Set working directory to this project folder
# 3. Run: source("run_r_analysis_complete.R")
#
# Required packages will be installed automatically if missing.
# ==============================================================================

message("
============================================================
HEDGE FUND LETTER LINGUISTIC ANALYSIS - R VERSION
============================================================
")

# ==============================================================================
# 1. PACKAGE MANAGEMENT AND SETUP
# ==============================================================================

# Define required packages
required_packages <- c(
  "tidyverse",    # Data manipulation and visualization
  "tidytext",     # Text analysis
  "textdata",     # Sentiment lexicons
  "tm",           # Text mining
  "SnowballC",    # Stemming
  "wordcloud",    # Word clouds
  "ggplot2",      # Advanced plotting
  "corrplot",     # Correlation plots
  "scales",       # Scale functions
  "lubridate",    # Date handling
  "stringr",      # String manipulation
  "broom",        # Tidying model outputs
  "psych",        # Psychological analysis tools
  "irr"           # Inter-rater reliability (for validation)
)

# Install missing packages
install_missing <- function(packages) {
  missing <- packages[!(packages %in% installed.packages()[,"Package"])]
  if(length(missing)) {
    message("Installing missing packages: ", paste(missing, collapse = ", "))
    install.packages(missing, repos = "https://cran.rstudio.com/")
  } else {
    message("All required packages are already installed.")
  }
}

message("Checking and installing required packages...")
install_missing(required_packages)

# Load libraries
lapply(required_packages, library, character.only = TRUE)
message("✓ All packages loaded successfully")

# Set working directory to script location
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
message("Working directory set to: ", getwd())

# ==============================================================================
# 2. DATA LOADING AND PREPARATION
# ==============================================================================

load_hedge_fund_data <- function(filepath = "output/hedge_fund_letters_r_ready_20251109_235818.csv") {
  "
  Load and prepare hedge fund letter data for analysis
  "
  if (!file.exists(filepath)) {
    stop("Data file not found. Please run the Python pipeline first to generate the data.")
  }

  message("Loading hedge fund data from: ", filepath)
  data <- read_csv(filepath, show_col_types = FALSE)

  # Convert date columns
  if("letter_date" %in% colnames(data)) {
    data$letter_date <- as.Date(data$letter_date)
  }

  message("Loaded ", nrow(data), " hedge fund letters")
  message("Date range: ", min(data$year), " - ", max(data$year))
  message("Managers: ", paste(unique(data$manager), collapse = ", "))

  return(data)
}

# Load the data
hedge_fund_data <- load_hedge_fund_data()

# ==============================================================================
# 3. SENTIMENT ANALYSIS
# ==============================================================================

perform_sentiment_analysis <- function(data) {
  message("\\nPerforming sentiment analysis...")

  # Tokenize text
  tokens <- data %>%
    select(id, manager, fund_name, year, quarter, clean_body_text) %>%
    unnest_tokens(word, clean_body_text) %>%
    anti_join(stop_words, by = "word")

  # Perform sentiment analysis
  sentiment_scores <- tokens %>%
    inner_join(get_sentiments("bing"), by = "word") %>%
    count(id, sentiment) %>%
    spread(sentiment, n, fill = 0) %>%
    mutate(sentiment_score = positive - negative,
           sentiment_polarity = sentiment_score / (positive + negative + 0.001))

  # Calculate overall sentiment per letter
  sentiment_summary <- sentiment_scores %>%
    left_join(data %>% select(id, manager, fund_name, year, quarter), by = "id") %>%
    select(id, manager, fund_name, year, quarter, sentiment_polarity, sentiment_score, positive, negative)

  message("✓ Sentiment analysis complete")
  return(sentiment_summary)
}

sentiment_data <- perform_sentiment_analysis(hedge_fund_data)

# ==============================================================================
# 4. OVERCONFIDENCE DETECTION
# ==============================================================================

detect_overconfidence <- function(data) {
  message("\\nDetecting overconfidence indicators...")

  # Define overconfidence keywords
  overconfidence_keywords <- c(
    "certain", "sure", "definitely", "absolutely", "undoubtedly",
    "confident", "guarantee", "promise", "assure", "convince",
    "excellent", "outstanding", "superior", "best", "leading",
    "unparalleled", "unique", "exceptional", "remarkable", "extraordinary"
  )

  # Tokenize and count overconfidence words
  overconfidence_tokens <- data %>%
    select(id, manager, fund_name, year, quarter, clean_body_text) %>%
    unnest_tokens(word, clean_body_text) %>%
    filter(word %in% overconfidence_keywords) %>%
    count(id, word) %>%
    group_by(id) %>%
    summarise(overconfidence_words = sum(n), .groups = "drop")

  # Calculate overconfidence score (words per 1000 words of text)
  text_lengths <- data %>%
    select(id, clean_body_text) %>%
    mutate(text_length = str_count(clean_body_text, "\\w+")) %>%
    select(id, text_length)

  overconfidence_scores <- overconfidence_tokens %>%
    left_join(text_lengths, by = "id") %>%
    mutate(overconfidence_rate = overconfidence_words / (text_length / 1000)) %>%
    replace_na(list(overconfidence_rate = 0, overconfidence_words = 0)) %>%
    left_join(data %>% select(id, manager, fund_name, year, quarter), by = "id") %>%
    select(id, manager, fund_name, year, quarter, overconfidence_rate, overconfidence_words, text_length)

  message("✓ Overconfidence detection complete")
  return(overconfidence_scores)
}

overconfidence_data <- detect_overconfidence(hedge_fund_data)

# ==============================================================================
# 5. LINGUISTIC FEATURES EXTRACTION
# ==============================================================================

extract_linguistic_features <- function(data) {
  message("\\nExtracting linguistic features...")

  features <- data %>%
    select(id, manager, fund_name, year, quarter, clean_body_text) %>%
    mutate(
      # Basic text statistics
      word_count = str_count(clean_body_text, "\\w+"),
      sentence_count = str_count(clean_body_text, "[.!?]"),
      avg_words_per_sentence = word_count / sentence_count,

      # Optimism indicators
      optimism_rate = str_count(clean_body_text, regex("will|shall|expect|anticipate|project|forecast|predict", ignore_case = TRUE)) / word_count * 100,

      # Risk language
      risk_rate = str_count(clean_body_text, regex("risk|uncertain|volatile|fluctuat|decline|fall|drop|loss", ignore_case = TRUE)) / word_count * 100,

      # Performance language
      performance_rate = str_count(clean_body_text, regex("return|performance|alpha|beta|sharpe|sortino", ignore_case = TRUE)) / word_count * 100
    )

  message("✓ Linguistic feature extraction complete")
  return(features)
}

linguistic_features <- extract_linguistic_features(hedge_fund_data)

# ==============================================================================
# 6. CORRELATION ANALYSIS
# ==============================================================================

perform_correlation_analysis <- function(sentiment_data, overconfidence_data, linguistic_features, hedge_fund_data) {
  message("\\nAnalyzing correlations between language and performance...")

  # Combine all data
  correlation_data <- sentiment_data %>%
    left_join(overconfidence_data %>% select(id, overconfidence_rate), by = "id") %>%
    left_join(linguistic_features %>% select(id, optimism_rate, risk_rate, performance_rate), by = "id") %>%
    left_join(hedge_fund_data %>% select(id, sp500_alpha, russell2000_alpha), by = "id")

  # Calculate correlations
  numeric_cols <- correlation_data %>%
    select(where(is.numeric)) %>%
    select(-id, -year, -quarter)

  correlation_matrix <- cor(numeric_cols, use = "pairwise.complete.obs")

  # Create correlation plot
  png("analysis_output/r_correlation_analysis.png", width = 800, height = 600)
  corrplot(correlation_matrix,
           method = "color",
           type = "upper",
           addCoef.col = "black",
           tl.col = "black",
           tl.srt = 45,
           title = "Language-Performance Correlations",
           mar = c(0,0,2,0))
  dev.off()

  # Find strongest correlations with alpha
  alpha_correlations <- correlation_matrix["sp500_alpha", ]
  alpha_correlations <- alpha_correlations[!is.na(alpha_correlations)]
  alpha_correlations <- alpha_correlations[order(abs(alpha_correlations), decreasing = TRUE)]

  message("✓ Correlation analysis complete")
  message("Top correlations with S&P 500 alpha:")
  for(i in 1:min(5, length(alpha_correlations))) {
    var_name <- names(alpha_correlations)[i]
    corr_value <- alpha_correlations[i]
    message(sprintf("  %d. %s: %.3f", i, var_name, corr_value))
  }

  return(list(
    correlation_matrix = correlation_matrix,
    alpha_correlations = alpha_correlations,
    correlation_data = correlation_data
  ))
}

correlation_results <- perform_correlation_analysis(sentiment_data, overconfidence_data, linguistic_features, hedge_fund_data)

# ==============================================================================
# 7. TIME-SERIES ANALYSIS
# ==============================================================================

perform_time_series_analysis <- function(sentiment_data, overconfidence_data, linguistic_features, hedge_fund_data) {
  message("\\nPerforming time-series analysis...")

  # Combine data for time series
  time_series_data <- sentiment_data %>%
    left_join(overconfidence_data %>% select(id, overconfidence_rate), by = "id") %>%
    left_join(linguistic_features %>% select(id, optimism_rate, risk_rate, performance_rate), by = "id") %>%
    left_join(hedge_fund_data %>% select(id, sp500_alpha, russell2000_alpha, letter_date), by = "id") %>%
    mutate(quarter_date = as.Date(paste0(year, "-", quarter*3, "-01")))

  # Create time series plot
  png("analysis_output/r_time_series_analysis.png", width = 1000, height = 800)

  # Set up plotting area for multiple plots
  par(mfrow = c(2, 2))

  # Plot 1: Sentiment over time
  plot(time_series_data$quarter_date, time_series_data$sentiment_polarity,
       type = "l", col = "blue", lwd = 2,
       xlab = "Date", ylab = "Sentiment Polarity",
       main = "Sentiment Polarity Over Time")
  points(time_series_data$quarter_date, time_series_data$sentiment_polarity, col = "blue", pch = 19)

  # Plot 2: Overconfidence over time
  plot(time_series_data$quarter_date, time_series_data$overconfidence_rate,
       type = "l", col = "red", lwd = 2,
       xlab = "Date", ylab = "Overconfidence Rate",
       main = "Overconfidence Rate Over Time")
  points(time_series_data$quarter_date, time_series_data$overconfidence_rate, col = "red", pch = 19)

  # Plot 3: S&P 500 Alpha over time
  plot(time_series_data$quarter_date, time_series_data$sp500_alpha,
       type = "l", col = "green", lwd = 2,
       xlab = "Date", ylab = "S&P 500 Alpha",
       main = "S&P 500 Alpha Over Time")
  points(time_series_data$quarter_date, time_series_data$sp500_alpha, col = "green", pch = 19)
  abline(h = 0, col = "gray", lty = 2)

  # Plot 4: Risk language over time
  plot(time_series_data$quarter_date, time_series_data$risk_rate,
       type = "l", col = "purple", lwd = 2,
       xlab = "Date", ylab = "Risk Language Rate",
       main = "Risk Language Over Time")
  points(time_series_data$quarter_date, time_series_data$risk_rate, col = "purple", pch = 19)

  dev.off()

  message("✓ Time-series analysis complete")
  return(time_series_data)
}

time_series_results <- perform_time_series_analysis(sentiment_data, overconfidence_data, linguistic_features, hedge_fund_data)

# ==============================================================================
# 8. WORD FREQUENCY ANALYSIS
# ==============================================================================

perform_word_frequency_analysis <- function(data) {
  message("\\nAnalyzing word frequencies...")

  # Tokenize and count words
  word_freq <- data %>%
    select(id, manager, fund_name, year, quarter, clean_body_text) %>%
    unnest_tokens(word, clean_body_text) %>%
    anti_join(stop_words, by = "word") %>%
    count(word, sort = TRUE) %>%
    filter(n > 1)  # Remove very rare words

  # Create word cloud
  png("analysis_output/r_word_frequency_analysis.png", width = 800, height = 600)
  wordcloud(words = word_freq$word,
            freq = word_freq$n,
            min.freq = 3,
            max.words = 100,
            random.order = FALSE,
            rot.per = 0.35,
            colors = brewer.pal(8, "Dark2"),
            scale = c(3, 0.5))
  dev.off()

  # Top words by frequency
  top_words <- word_freq %>% head(20)

  message("✓ Word frequency analysis complete")
  message("Top 10 most frequent words:")
  for(i in 1:min(10, nrow(top_words))) {
    message(sprintf("  %d. %s (%d)", i, top_words$word[i], top_words$n[i]))
  }

  return(list(word_freq = word_freq, top_words = top_words))
}

word_freq_results <- perform_word_frequency_analysis(hedge_fund_data)

# ==============================================================================
# 9. SAVE COMPREHENSIVE RESULTS
# ==============================================================================

message("\\nSaving comprehensive results...")

# Combine all results
comprehensive_results <- sentiment_data %>%
  left_join(overconfidence_data %>% select(id, overconfidence_rate, overconfidence_words), by = "id") %>%
  left_join(linguistic_features %>% select(id, word_count, sentence_count, avg_words_per_sentence,
                                          optimism_rate, risk_rate, performance_rate), by = "id") %>%
  left_join(hedge_fund_data %>% select(id, sp500_alpha, russell2000_alpha, letter_date), by = "id")

# Save comprehensive results
write_csv(comprehensive_results, "analysis_output/r_comprehensive_analysis_results.csv")

# Create summary statistics
summary_stats <- list(
  total_letters = nrow(hedge_fund_data),
  managers = unique(hedge_fund_data$manager),
  date_range = c(min(hedge_fund_data$year), max(hedge_fund_data$year)),
  avg_sentiment = mean(sentiment_data$sentiment_polarity, na.rm = TRUE),
  avg_overconfidence = mean(overconfidence_data$overconfidence_rate, na.rm = TRUE),
  top_correlations = list(
    sp500_alpha = correlation_results$alpha_correlations[1:5]
  )
)

# Save summary
write_json(summary_stats, "analysis_output/r_analysis_summary.json", pretty = TRUE)

message("✓ All results saved to analysis_output/ directory")

# ==============================================================================
# 10. FINAL SUMMARY
# ==============================================================================

message("
============================================================
R ANALYSIS COMPLETE
============================================================
")

message("Total letters analyzed: ", nrow(hedge_fund_data))
message("Managers: ", paste(unique(hedge_fund_data$manager), collapse = ", "))
message("Date range: ", min(hedge_fund_data$year), " - ", max(hedge_fund_data$year))

message("\\nKey findings:")
message("Average sentiment polarity: ", round(mean(sentiment_data$sentiment_polarity, na.rm = TRUE), 3))
message("Average overconfidence rate: ", round(mean(overconfidence_data$overconfidence_rate, na.rm = TRUE), 3))

message("\\nFiles created in 'analysis_output/' directory:")
message("- r_comprehensive_analysis_results.csv (complete dataset)")
message("- r_correlation_analysis.png (correlation heatmap)")
message("- r_time_series_analysis.png (time series plots)")
message("- r_word_frequency_analysis.png (word frequencies)")
message("- r_analysis_summary.json (summary statistics)")

message("\\n[SUCCESS] R analysis completed successfully!")

# ==============================================================================
# END OF SCRIPT
# ==============================================================================
