import pandas as pd
import numpy as np
import os
from src.data import MarketDataLoader, MacroDataLoader, NewsDataLoader
from src.features import TechnicalFeatures, MicrostructureFeatures, FractionalDifferentiator, SemanticFeatureExtractor

class DataPipeline:
    def __init__(self, use_news=False, use_macro=True):
        self.use_news = use_news
        self.market_loader = MarketDataLoader()
        self.macro_loader = MacroDataLoader() if use_macro else None
        self.news_loader = NewsDataLoader() if use_news else None
        
        self.tech_features = TechnicalFeatures()
        self.micro_features = MicrostructureFeatures()
        self.frac_diff = FractionalDifferentiator()
        self.semantic = SemanticFeatureExtractor() if use_news else None
        
    def run_etl(self, ticker: str, start_date: str) -> pd.DataFrame:
        """
        Extract, Transform, Load logic.
        """
        print(f"--- ETL Started for {ticker} ---")
        
        # 1. EXTRACT
        df = self.market_loader.fetch_ohlcv(ticker, start_date)
        if df.empty: return pd.DataFrame()

        # 1.1 VIX (Added to match Notebook)
        df_vix = self.market_loader.fetch_vix(start_date)
        if not df_vix.empty:
            df = df.join(df_vix, how='left')
            df['VIX'] = df['VIX'].ffill().bfill()
        else:
            df['VIX'] = 0.0

        if self.macro_loader:
            try:
                df_macro = self.macro_loader.fetch_macro_data(start_date)
                if not df_macro.empty:
                    df = df.join(df_macro, how='left')
                    df[['US_CPI', 'US_GDP', 'US_FEDRATE']] = df[['US_CPI', 'US_GDP', 'US_FEDRATE']].ffill().bfill()
                else: raise Exception()
            except:
                df['US_CPI'] = 250.0; df['US_GDP'] = 20000.0; df['US_FEDRATE'] = 5.0

        # 2. TRANSFORM (Features)
        df = self.tech_features.add_all_features(df)
        df = self.micro_features.add_all_features(df)
        
        # Frac Diff (Matched with Notebook)
        df = df.dropna()
        try:
            # d=0.45 is the value used in the notebook
            diff_series = self.frac_diff.frac_diff_fixed_width(df['Close'], d=0.45)
            df['Close_Frac'] = diff_series
        except Exception as e:
            print(f"FracDiff Error: {e}")
            df['Close_Frac'] = df['Close'].diff() # Fallback
        
        if self.use_news and self.news_loader:
            try:
                news_df = self.news_loader.fetch_news("Indian Economy", from_date=start_date)
                if not news_df.empty and self.semantic:
                    daily_sent = self.semantic.process_daily_news(news_df)
                    if not daily_sent.empty: df = df.join(daily_sent, how='left')
            except: pass

        # Embeddings Pad
        emb_cols = [c for c in df.columns if 'news_emb' in c]
        if not emb_cols:
            for i in range(10): df[f'news_emb_{i}'] = 0.0
        else:
            df[emb_cols] = df[emb_cols].fillna(0.0)
            
        df = df.dropna()
        return df

    def get_training_data(self, ticker: str, start_date: str, target_col='Close'):
        """
        Returns (X, y) for training.
        X: DataFrame of features (30 columns)
        y: Series of target (Close price)
        """
        df = self.run_etl(ticker, start_date)
        if df.empty: return None, None
        
        # 1. Extract Target
        # Ensure target is valid
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col} not found in dataframe.")
            
        y = df[target_col]
        
        # 2. Extract Features
        feature_cols = self.get_feature_list(df)
        X = df[feature_cols]
        
        # 3. Validation
        if X.shape[1] != 30:
            print(f"⚠️ Warning: Feature count is {X.shape[1]}, expected 30. Padding will be applied/checked inside run_etl.")
            
        return X, y

    def get_feature_list(self, df: pd.DataFrame) -> list:
        # Match Notebook Exclusion List
        exclude = ['date', 'Date', 'symbol', 'Ticker']
        features = [c for c in df.columns if c not in exclude]
        # features.sort() # Notebook does not strictly sort, but ordering matters for model. 
        # Usually train_v2 does: features = [c for c in df.columns if c not in exclude]
        # Let's keep it simple.
        return features