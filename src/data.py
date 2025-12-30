import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import os
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from fredapi import Fred
from newsapi import NewsApiClient

# Load environment variables
load_dotenv()

class MarketDataLoader:
    """
    Fetches OHLCV data for Indian Stocks via yfinance.
    """
    def __init__(self, cache_dir: str = "data_cache"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_ohlcv(self, ticker: str, start_date: str, end_date: str = None) -> pd.DataFrame:
        """
        Fetch OHLCV Data for a given ticker.
        Auto-appends .NS if missing.
        """
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            # Default to NSE
            ticker = f"{ticker}.NS"
        
        print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if df.empty:
                print(f"Warning: No data found for {ticker}")
                return df
            
            # Ensure standard columns
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns] # Handle multi-index if single ticker
            # yfinance sometimes returns 'Adj Close', ensure we have 'Close'
            return df
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            return pd.DataFrame()

    def fetch_vix(self, start_date: str, end_date: str = None) -> pd.DataFrame:
        """
        Fetch India VIX or CBOE VIX.
        """
        try:
            # Try India VIX first
            vix = yf.download("^INDIAVIX", start=start_date, end=end_date, progress=False)
            if vix.empty:
                print("India VIX empty, trying CBOE VIX (^VIX)...")
                vix = yf.download("^VIX", start=start_date, end=end_date, progress=False)
            
            if not vix.empty:
                vix.columns = [c[0] if isinstance(c, tuple) else c for c in vix.columns]
                return vix[['Close']].rename(columns={'Close': 'VIX'})
            return pd.DataFrame()
        except Exception as e:
            print(f"Error fetching VIX: {e}")
            return pd.DataFrame()

class MacroDataLoader:
    """
    Fetches Macro data using FRED API (or pandas_datareader fallback).
    """
    def __init__(self):
        self.api_key = os.getenv("FRED_API_KEY")
        self.fred = Fred(api_key=self.api_key) if self.api_key else None
        
    def fetch_macro_data(self, start_date: str = '2015-01-01') -> pd.DataFrame:
        """
        Fetch key macro indicators:
        - CPIAUCSL (US CPI - Proxy for Global/US Inflation impact) -> Or India CPI if available via simple Series ID?
          FRED has 'INDM3520LQIN644N' etc for India, but standard US Macro is often used as global proxy.
          Let's try to get India specific if reliable, else US.
          Actually, `INDCPIALLMINMEI` is "Consumer Price Index: All Items for India".
          `INTDSRINM193N` is "Interest Rates: Discount Rate for India".
          Let's stick to the requested US Macro (CPIAUCSL, GDP, FEDFUNDS) as global liqudity proxies + India Inflation from WorldBank if needed.
          
        Using:
        - CPIAUCSL (US CPI)
        - GDP (US GDP)
        - FEDFUNDS (Fed Rates)
        """
        if not self.fred:
            print("FRED API Key missing. Skipping detailed Macro fetch.")
            return pd.DataFrame()
            
        print("Fetching Macro Data from FRED...")
        try:
            # Fetch Series
            cpi = self.fred.get_series('CPIAUCSL', observation_start=start_date)
            gdp = self.fred.get_series('GDP', observation_start=start_date)
            fed = self.fred.get_series('FEDFUNDS', observation_start=start_date)
            
            # Combine
            df = pd.DataFrame({
                'US_CPI': cpi,
                'US_GDP': gdp,
                'US_FEDRATE': fed
            })
            
            # Forward Fill (Macro data is monthly/quarterly)
            df = df.resample('D').ffill()
            return df
        except Exception as e:
            print(f"Error fetching FRED data: {e}")
            return pd.DataFrame()

class NewsDataLoader:
    """
    Fetches news using NewsAPI.
    """
    def __init__(self):
        self.api_key = os.getenv("NEWS_API_KEY")
        self.newsapi = NewsApiClient(api_key=self.api_key) if self.api_key else None

    def fetch_news(self, query: str = "Indian Economy", from_date: str = None, to_date: str = None) -> pd.DataFrame:
        if not self.newsapi:
            print("NewsAPI Key missing.")
            return pd.DataFrame()
        
        print(f"Fetching News for '{query}'...")
        try:
            # Fetch All Articles
            # NewsAPI 'everything' endpoint is limited to 1 month back for free plan
            # We handle this gracefully.
            all_articles = self.newsapi.get_everything(
                q=query,
                from_param=from_date,
                to=to_date,
                language='en',
                sort_by='relevancy',
                page_size=100
            )
            
            articles = all_articles.get('articles', [])
            if not articles:
                print("No articles found.")
                return pd.DataFrame()
                
            df = pd.DataFrame(articles)
            return df[['publishedAt', 'title', 'description', 'source']]
        except Exception as e:
            print(f"Error fetching news: {e}")
            return pd.DataFrame()
