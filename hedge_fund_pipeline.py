#!/usr/bin/env python3
"""
Hedge Fund Letter Analysis Pipeline
Automated collection and processing of hedge fund investor letters for linguistic analysis.
"""

import requests
from bs4 import BeautifulSoup
import pdfplumber
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
import yfinance as yf
import json
import os
from urllib.parse import urljoin
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
OUTPUT_DIR = './hedge_fund_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f'Outputs will be saved to: {OUTPUT_DIR}')


class HedgeFundScraper:
    """Web scraper for hedge fund investor letters"""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })

    def scrape_eriksen_letters(self, limit_years=5):
        """Scrape investor letters from Eriksen Capital Management"""
        base_url = "https://www.eriksencapitalmgmt.com"
        letters_url = f"{base_url}/investor-letters"

        print(f"Scraping Eriksen Capital from: {letters_url}")

        try:
            response = self.session.get(letters_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            letters = []
            current_year = datetime.now().year
            cutoff_year = current_year - limit_years

            for link in soup.find_all('a', href=re.compile(r'\.pdf$', re.IGNORECASE)):
                href = link.get('href')
                if href:
                    full_url = urljoin(base_url, href)
                    title = link.get_text().strip() or link.get('title', '') or href.split('/')[-1]

                    year_match = re.search(r'20\d{2}', title)
                    letter_year = int(year_match.group()) if year_match else None

                    if letter_year and letter_year >= cutoff_year:
                        letters.append({
                            'manager': 'Eriksen Capital Management',
                            'fund_name': 'Cedar Creek Partners LLC',
                            'url': full_url,
                            'title': title,
                            'source': 'eriksen',
                            'year': letter_year,
                            'scrape_date': datetime.now().isoformat()
                        })

            print(f"Found {len(letters)} Eriksen Capital letters")
            return letters

        except Exception as e:
            print(f"Error scraping Eriksen Capital: {e}")
            return []

    def scrape_alluvial_letters(self, limit_years=5):
        """Scrape partnership info from Alluvial Capital Management"""
        base_url = "https://alluvialcapital.com"
        info_url = f"{base_url}/partnership-info/"

        print(f"Scraping Alluvial Capital from: {info_url}")

        try:
            response = self.session.get(info_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            letters = []
            current_year = datetime.now().year
            cutoff_year = current_year - limit_years

            for link in soup.find_all('a', href=re.compile(r'\.pdf$', re.IGNORECASE)):
                href = link.get('href')
                if href:
                    full_url = urljoin(base_url, href)
                    title = link.get_text().strip() or link.get('title', '') or href.split('/')[-1]

                    year_match = re.search(r'20\d{2}', title)
                    letter_year = int(year_match.group()) if year_match else None

                    if (letter_year and letter_year >= cutoff_year and
                        any(term in title.lower() for term in ['letter', 'results', 'commentary', 'update'])):
                        letters.append({
                            'manager': 'Alluvial Capital Management',
                            'fund_name': 'Alluvial Fund, LP',
                            'url': full_url,
                            'title': title,
                            'source': 'alluvial',
                            'year': letter_year,
                            'scrape_date': datetime.now().isoformat()
                        })

            print(f"Found {len(letters)} Alluvial Capital letters")
            return letters

        except Exception as e:
            print(f"Error scraping Alluvial Capital: {e}")
            return []

    def download_pdf(self, url, output_path, max_retries=3):
        """Download a PDF file with retry logic"""
        for attempt in range(max_retries):
            try:
                response = self.session.get(url, timeout=60, stream=True)
                response.raise_for_status()

                content_type = response.headers.get('content-type', '').lower()
                if 'pdf' not in content_type and 'application/octet-stream' not in content_type:
                    print(f"URL does not point to a PDF: {url}")
                    return False

                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                    return True
                else:
                    print(f"Downloaded file is empty: {output_path}")
                    return False

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Download attempt {attempt + 1} failed, retrying: {e}")
                    time.sleep(2 ** attempt)
                else:
                    print(f"Failed to download {url} after {max_retries} attempts: {e}")
                    return False

        return False


class PDFProcessor:
    """Process PDF files to extract text and metadata"""

    def extract_text(self, pdf_path):
        """Extract text from PDF file"""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n\n"

                text = self._clean_extracted_text(text)
                return text.strip()

        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""

    def _clean_extracted_text(self, text):
        """Clean and normalize extracted PDF text"""
        if not text:
            return ""

        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            line = line.strip()
            if line and len(line) > 3:
                cleaned_lines.append(line)

        return '\n'.join(cleaned_lines)

    def extract_metadata_from_text(self, text, filename="", url=""):
        """Extract metadata from letter text and filename"""
        metadata = {
            'filename': filename,
            'url': url,
            'quarter': None,
            'year': None,
            'letter_date': None,
            'reported_fund_return': None,
            'performance_notes': "",
            'extraction_confidence': "low"
        }

        if not text:
            return metadata

        # Extract quarter and year from filename/URL
        filename_combined = f"{filename} {url}"

        quarter_patterns = [
            r'Q([1-4])[-_\s](20\d{2})',
            r'(20\d{2})[-_\s]Q([1-4])',
            r'Q([1-4])[-_\s]*(20\d{2})',
            r'(20\d{2})[-_\s]*Q([1-4])',
            r'Quarter\s*([1-4])\s*,?\s*(20\d{2})',
            r'(20\d{2})\s+Q([1-4])',
        ]

        for pattern in quarter_patterns:
            match = re.search(pattern, filename_combined, re.IGNORECASE)
            if match:
                try:
                    groups = match.groups()
                    if pattern.startswith(r'Q') or pattern.startswith(r'Quarter'):
                        metadata['quarter'] = int(groups[0])
                        metadata['year'] = int(groups[1])
                    else:
                        metadata['year'] = int(groups[0])
                        metadata['quarter'] = int(groups[1])
                    metadata['extraction_confidence'] = "high"
                    break
                except:
                    continue

        if not metadata['year']:
            year_match = re.search(r'20\d{2}', filename_combined)
            if year_match:
                potential_year = int(year_match.group())
                current_year = datetime.now().year
                if 2000 <= potential_year <= current_year + 1:
                    metadata['year'] = potential_year
                    metadata['extraction_confidence'] = "medium"

        # Extract performance numbers
        perf_patterns = [
            r'return(?:ed|ing|s)?\s+(?:was|of|for\s+the\s+(?:quarter|period))?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'performance\s+(?:was|of|for\s+the\s+(?:quarter|period))?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'([+-]?\d+(?:\.\d+)?)\s*%\s*(?:return|this\s+quarter|net|gross|for\s+the\s+(?:quarter|period))',
            r'(?:up|down|gained|lost)\s+([+-]?\d+(?:\.\d+)?)\s*%',
            r'fund\s+(?:returned|was\s+(?:up|down)|gained|lost)?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'(?:for\s+the\s+(?:quarter|period)|quarter)[,:]?\s+(?:the\s+)?(?:fund|portfolio)\s+(?:was|returned|gained|lost)?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'(?:fund|portfolio|partnership)\s+(?:was|is)?\s*(?:up|down|increased|decreased)\s+([+-]?\d+(?:\.\d+)?)\s*%',
            r'(?:generated|produced|achieved)\s+a\s+(?:return|gain)\s+of\s+([+-]?\d+(?:\.\d+)?)\s*%',
            r'period[,:]?\s+([+-]?\d+(?:\.\d+)?)\s*%',
            r'quarter[,:]?\s+(?:we|the\s+fund)?\s*(?:returned|gained|lost)?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'([+-]?\d+(?:\.\d+)?)\s*%\s+(?:in|for)\s+(?:the\s+)?(?:quarter|period)',
            r'result(?:s)?\s+(?:of|was)?\s*([+-]?\d+(?:\.\d+)?)\s*%',
            r'(?:fund|portfolio|partnership)\s+(?:declined|fell|dropped)\s+([+-]?\d+(?:\.\d+)?)\s*%',
        ]

        performance_candidates = []
        negative_patterns = [r'declined', r'fell', r'dropped', r'lost', r'down']

        for pattern in perf_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    perf = float(match.group(1))
                    context = match.group(0).lower()
                    is_negative = any(neg in context for neg in negative_patterns)

                    if is_negative and perf > 0:
                        perf = -perf

                    if -50 <= perf <= 100:
                        performance_candidates.append(perf)
                except:
                    continue

        if performance_candidates:
            metadata['reported_fund_return'] = performance_candidates[0]
            metadata['performance_notes'] = f"Found {len(performance_candidates)} performance numbers, using {performance_candidates[0]}%"
        else:
            metadata['performance_notes'] = "No performance numbers found in text"

        return metadata


class BenchmarkData:
    """Retrieve and calculate benchmark performance data"""

    def __init__(self):
        self.benchmarks = {
            'SP500': '^GSPC',
            'Russell2000': '^RUT'
        }
        self._cache = {}

    def get_quarterly_performance(self, year, quarter, benchmark='SP500'):
        """Get quarterly performance for a benchmark index"""
        if benchmark not in self.benchmarks:
            print(f"Unknown benchmark: {benchmark}")
            return None

        ticker = self.benchmarks[benchmark]
        cache_key = f"{benchmark}_{year}_Q{quarter}"

        if cache_key in self._cache:
            return self._cache[cache_key]

        quarter_ranges = {
            1: {'start': f"{year}-01-01", 'end': f"{year}-04-01"},
            2: {'start': f"{year}-04-01", 'end': f"{year}-07-01"},
            3: {'start': f"{year}-07-01", 'end': f"{year}-10-01"},
            4: {'start': f"{year}-10-01", 'end': f"{year+1}-01-01"},
        }

        if quarter not in quarter_ranges:
            print(f"Invalid quarter: {quarter}")
            return None

        date_range = quarter_ranges[quarter]

        try:
            print(f"Fetching {benchmark} data for Q{quarter} {year}...")

            data = yf.download(
                ticker,
                start=date_range['start'],
                end=date_range['end'],
                progress=False
            )

            if data.empty or len(data) < 2:
                print(f"Insufficient data for {benchmark} Q{quarter} {year}")
                self._cache[cache_key] = None
                return None

            try:
                if isinstance(data.columns, pd.MultiIndex):
                    try:
                        adj_close = data[('Adj Close', ticker)]
                    except KeyError:
                        adj_close = data[('Close', ticker)]
                else:
                    try:
                        adj_close = data['Adj Close']
                    except KeyError:
                        adj_close = data['Close']
            except Exception as e:
                print(f"Error accessing price data: {e}")
                self._cache[cache_key] = None
                return None

            start_price = float(adj_close.iloc[0])
            end_price = float(adj_close.iloc[-1])

            quarterly_return = (end_price - start_price) / start_price

            return_pct = quarterly_return * 100
            print(f"{benchmark} Q{quarter} {year}: {return_pct:.2f}%")

            self._cache[cache_key] = quarterly_return
            return quarterly_return

        except Exception as e:
            print(f"Error fetching {benchmark} data for Q{quarter} {year}: {e}")
            self._cache[cache_key] = None
            return None

    def calculate_alpha(self, fund_performance, benchmark_performance):
        """Calculate alpha as fund performance minus benchmark"""
        if fund_performance is not None and benchmark_performance is not None:
            alpha = fund_performance - benchmark_performance
            alpha_pct = alpha * 100
            print(f"Alpha calculation: {fund_performance*100:.1f}% - {benchmark_performance*100:.1f}% = {alpha_pct:.1f}%")
            return alpha

        return None

    def get_multiple_benchmarks(self, year, quarter):
        """Get performance for both major benchmarks"""
        results = {}

        for benchmark_name in ['SP500', 'Russell2000']:
            perf = self.get_quarterly_performance(year, quarter, benchmark_name)
            results[benchmark_name.lower()] = perf
            time.sleep(0.5)

        return results


class HedgeClauseIdentifier:
    """Identify and separate hedge clauses from main letter content"""

    def __init__(self):
        self.disclaimer_keywords = {
            'headings': [
                'disclaimer', 'disclaimers', 'legal disclaimer', 'important notice',
                'forward-looking statements', 'forward looking', 'risk factors',
                'important information', 'legal notice', 'regulatory notice'
            ],
            'content': [
                'past performance', 'no guarantee', 'not indicative', 'future results',
                'investment risk', 'loss of capital', 'not investment advice',
                'accredited investor', 'qualified purchaser', 'regulation d',
                'securities act', 'investment company act', 'private fund',
                'limited partnership', 'offering memorandum', 'confidential',
                'hypothetical', 'simulated', 'forward-looking', 'no representation',
                'not an offer', 'not solicitation', 'prospectus', 'material risks'
            ]
        }

    def split_text_into_sections(self, text):
        """Split text into paragraphs/sections for analysis"""
        if not text:
            return []

        sections = re.split(r'\n\s*\n|\n\n', text)

        cleaned_sections = []
        for section in sections:
            section = section.strip()
            if section and len(section) > 10:
                cleaned_sections.append(section)

        return cleaned_sections

    def is_hedge_clause(self, text_section):
        """Determine if a text section is a hedge clause"""
        if not text_section or len(text_section) < 20:
            return False

        text_lower = text_section.lower()

        first_line = text_lower.split('\n')[0][:100]
        heading_matches = sum(1 for heading in self.disclaimer_keywords['headings']
                              if heading in first_line)

        content_matches = sum(1 for keyword in self.disclaimer_keywords['content']
                              if keyword in text_lower)

        if heading_matches > 0 or content_matches >= 3:
            return True

        return False

    def separate_hedge_clauses(self, full_text):
        """Separate main content from hedge clauses"""
        if not full_text:
            return {
                'main_content': '',
                'hedge_clauses': '',
                'separation_method': 'no_text'
            }

        sections = self.split_text_into_sections(full_text)

        main_content_sections = []
        hedge_clause_sections = []

        for section in sections:
            if self.is_hedge_clause(section):
                hedge_clause_sections.append(section)
            else:
                main_content_sections.append(section)

        main_content = '\n\n'.join(main_content_sections)
        hedge_clauses = '\n\n'.join(hedge_clause_sections)

        method = 'keyword_based' if hedge_clause_sections else 'no_clauses_found'

        return {
            'main_content': main_content,
            'hedge_clauses': hedge_clauses,
            'separation_method': method,
            'sections_analyzed': len(sections),
            'hedge_sections_found': len(hedge_clause_sections)
        }


class HedgeFundPipeline:
    """Main pipeline for processing hedge fund letters"""

    def __init__(self):
        self.scraper = HedgeFundScraper()
        self.pdf_processor = PDFProcessor()
        self.benchmark_data = BenchmarkData()
        self.clause_identifier = HedgeClauseIdentifier()

        self.pdf_dir = os.path.join(OUTPUT_DIR, 'pdfs')
        self.data_dir = os.path.join(OUTPUT_DIR, 'data')
        os.makedirs(self.pdf_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

        print("Hedge Fund Letter Analysis Pipeline initialized")

    def run_complete_pipeline(self, limit_years=3):
        """Run the complete pipeline from scraping to analysis"""
        print(f"\nStarting complete pipeline for last {limit_years} years")
        print("=" * 60)

        # Step 1: Scrape letters
        print("\nStep 1: Scraping investor letters...")

        letters_data = []
        eriksen_letters = self.scraper.scrape_eriksen_letters(limit_years)
        letters_data.extend(eriksen_letters)

        alluvial_letters = self.scraper.scrape_alluvial_letters(limit_years)
        letters_data.extend(alluvial_letters)

        total_letters = len(letters_data)
        print(f"Found {total_letters} total letters to process")

        if total_letters == 0:
            print("No letters found. Check internet connection and try again.")
            return pd.DataFrame()

        # Step 2: Process each letter
        print("\nStep 2: Processing letters (download, extract, analyze)...")

        processed_letters = []

        for i, letter in enumerate(letters_data):
            print(f"\nProcessing letter {i+1}/{total_letters}: {letter['title'][:60]}...")

            safe_title = re.sub(r'[^a-zA-Z0-9]', '_', letter['title'][:50])
            pdf_filename = os.path.join(self.pdf_dir, f"{letter['source']}_{i+1}_{safe_title}.pdf")

            if self.scraper.download_pdf(letter['url'], pdf_filename):
                print(f"  Downloaded: {os.path.basename(pdf_filename)}")

                raw_text = self.pdf_processor.extract_text(pdf_filename)

                if raw_text and len(raw_text) > 100:
                    print(f"  Extracted {len(raw_text)} characters of text")

                    metadata = self.pdf_processor.extract_metadata_from_text(
                        raw_text, letter['title'], letter['url']
                    )

                    print(f"  Metadata: Year={metadata['year']}, Q{metadata['quarter']}, "
                          f"Performance={metadata['reported_fund_return']}% ")

                    benchmark_results = {'sp500_performance': None, 'russell2000_performance': None,
                                       'sp500_alpha': None, 'russell2000_alpha': None}

                    if metadata['year'] and metadata['quarter']:
                        year, quarter = metadata['year'], metadata['quarter']

                        benchmarks = self.benchmark_data.get_multiple_benchmarks(year, quarter)

                        benchmark_results['sp500_performance'] = benchmarks['sp500']
                        benchmark_results['russell2000_performance'] = benchmarks['russell2000']

                        if metadata['reported_fund_return'] is not None:
                            fund_return_decimal = metadata['reported_fund_return'] / 100

                            benchmark_results['sp500_alpha'] = self.benchmark_data.calculate_alpha(
                                fund_return_decimal, benchmarks['sp500']
                            )

                            benchmark_results['russell2000_alpha'] = self.benchmark_data.calculate_alpha(
                                fund_return_decimal, benchmarks['russell2000']
                            )

                    print("  Analyzing for hedge clauses...")
                    clause_separation = self.clause_identifier.separate_hedge_clauses(raw_text)

                    print(f"  Found {clause_separation['hedge_sections_found']} hedge sections "
                          f"({clause_separation['separation_method']})")

                    letter_record = {
                        'id': f"{letter['source']}_{i+1}",
                        **letter,
                        'raw_text': raw_text,
                        'quarter': metadata['quarter'],
                        'letter_date': metadata['letter_date'],
                        'reported_fund_return': metadata['reported_fund_return'],
                        'performance_notes': metadata['performance_notes'],
                        'extraction_confidence': metadata['extraction_confidence'],
                        'clean_body_text': clause_separation['main_content'],
                        'hedge_clause_text': clause_separation['hedge_clauses'],
                        'hedge_separation_method': clause_separation['separation_method'],
                        'hedge_sections_count': clause_separation['hedge_sections_found'],
                        **benchmark_results,
                        'processing_date': datetime.now().isoformat(),
                        'processing_status': 'success',
                        'notes': ''
                    }

                else:
                    print("  Could not extract sufficient text from PDF")
                    letter_record = {
                        **letter,
                        'processing_status': 'text_extraction_failed',
                        'notes': 'Could not extract text from PDF'
                    }

            else:
                print(f"  Could not download PDF: {letter['url']}")
                letter_record = {
                    **letter,
                    'processing_status': 'download_failed',
                    'notes': f'Could not download PDF from {letter["url"]}'
                }

            processed_letters.append(letter_record)
            time.sleep(2)

        # Step 3: Create final dataset
        print("\nStep 3: Creating final dataset")

        df = pd.DataFrame(processed_letters)

        successful = len(df[df['processing_status'] == 'success'])
        total = len(df)

        print(f"Pipeline complete!")
        print(f"   Processed: {successful}/{total} letters successfully")
        print(f"   Funds: {df['fund_name'].nunique() if 'fund_name' in df.columns else 'N/A'}")

        if successful > 0:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            csv_path = os.path.join(OUTPUT_DIR, f'hedge_fund_letters_{timestamp}.csv')
            json_path = os.path.join(OUTPUT_DIR, f'hedge_fund_letters_{timestamp}.json')
            r_csv_path = os.path.join(OUTPUT_DIR, f'hedge_fund_letters_r_ready_{timestamp}.csv')

            df.to_csv(csv_path, index=False)
            print(f"   Saved CSV: {csv_path}")

            df.to_json(json_path, orient='records', indent=2)
            print(f"   Saved JSON: {json_path}")

            r_columns = [
                'id', 'manager', 'fund_name', 'year', 'quarter', 'letter_date',
                'reported_fund_return', 'sp500_performance', 'russell2000_performance',
                'sp500_alpha', 'russell2000_alpha', 'clean_body_text', 'hedge_clause_text',
                'url', 'processing_status'
            ]
            r_columns = [col for col in r_columns if col in df.columns]
            r_df = df[r_columns]

            r_df.to_csv(r_csv_path, index=False)
            print(f"   Saved R-ready CSV: {r_csv_path}")

            print("\nFiles ready for analysis!")
            print(f"   - Files saved to: {OUTPUT_DIR}")
            print("   - 'clean_body_text' contains main letter text (hedge clauses removed)")
            print("   - Alpha columns show outperformance vs. benchmarks")

        return df


def main():
    """Main execution function"""
    print("="*60)
    print("Hedge Fund Letter Analysis Pipeline")
    print("="*60)
    
    pipeline = HedgeFundPipeline()
    results_df = pipeline.run_complete_pipeline(limit_years=3)

    if not results_df.empty:
        print("\n" + "="*60)
        print("FINAL SUMMARY")
        print("="*60)
        
        successful = results_df[results_df['processing_status'] == 'success']
        print(f"Total letters processed: {len(results_df)}")
        print(f"Successfully processed: {len(successful)}")
        print(f"Funds covered: {successful['fund_name'].nunique()}")
        print(f"Date range: {successful['year'].min()} - {successful['year'].max()}")
        
        if len(successful) > 0:
            print(f"\nPerformance data available: {successful['reported_fund_return'].notna().sum()} letters")
            print(f"Average return: {successful['reported_fund_return'].mean():.2f}%")
            print(f"S&P 500 data: {successful['sp500_performance'].notna().sum()}/{len(successful)} letters")
            print(f"Average alpha vs S&P 500: {successful['sp500_alpha'].mean()*100:.2f}%")


if __name__ == "__main__":
    main()