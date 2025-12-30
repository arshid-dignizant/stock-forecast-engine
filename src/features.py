import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
import pandas as pd
import numpy as np
from typing import List
from sklearn.decomposition import PCA
from statsmodels.tsa.stattools import adfuller

class FractionalDifferentiator:
    """
    Implements Fractional Differentiation to preserve memory while achieving stationarity.
    Ref: Lopez de Prado (2018)
    """
    def __init__(self, threshold=1e-4):
        self.threshold = threshold

    def get_weights(self, d, size):
        """
        Calculate weights for fractional differentiation.
        """
        w = [1.]
        for k in range(1, size):
            w_k = -w[-1] / k * (d - k + 1)
            w.append(w_k)
        w = np.array(w[::-1]).reshape(-1, 1)
        return w

    def frac_diff_fixed_width(self, series, d, window_width=None):
        """
        Apply fractional differentiation with a fixed window.
        If window_width is None, it uses the length of the series (expanding window concept, but truncated by weights).
        Actually, for fixed width, we usually truncate weights where w < threshold.
        """
        # 1. generated weights
        # We need enough weights validation
        w = [1.]
        k = 1
        while True:
            w_k = -w[-1] / k * (d - k + 1)
            if abs(w_k) < self.threshold:
                break
            w.append(w_k)
            k += 1
        w = np.array(w[::-1]).reshape(-1, 1)
        width = len(w)
        
        # 2. Apply weights
        # series must be a series or dataframe
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0] # take first col
            
        output = []
        # simple non-vectorized loop for clarity on "fixed width"
        # Can be optimized with rolling dot product
        # Pandas rolling apply is slow. 
        # Numpy convolution is faster.
        
        # We need to drop the first (width - 1) observations
        vals = series.values
        if len(vals) < width:
            return pd.Series(np.nan, index=series.index)
            
        # Convolve
        # mode='valid' returns only calculating where signals completely overlap
        # Valid part of convolution
        diff = np.convolve(vals, w.flatten(), mode='valid')
        
        # Re-index
        # The first valid point is at index (width - 1)
        return pd.Series(diff, index=series.index[width-1:])

    def find_min_d(self, series, p_value_threshold=0.05, step=0.1):
        """
        Search for minimum d in [0, 1] that passes ADF test.
        """
        # Simple grid search
        for d in np.arange(0, 1.01, step):
            if d == 0:
                diff_series = series
            else:
                diff_series = self.frac_diff_fixed_width(series, d)
                
            diff_series = diff_series.dropna()
            if diff_series.empty:
                continue
                
            # ADF Test requires sufficient data points
            if len(diff_series) < 20:
                continue

            # ADF Test
            # autolag='AIC'
            try:
                result = adfuller(diff_series, maxlag=1, regression='c', autolag=None)
            except Exception:
                continue
            
            p_val = result[1]
            
            if p_val < p_value_threshold:
                return round(d, 2), diff_series
                
        return 1.0, series.diff().dropna() # Fallback to integer diff

class TechnicalFeatures:
    """
    Computes standard technical indicators.
    Tries to use TA-Lib, falls back to Pandas implementation.
    """
    def __init__(self):
        try:
            import talib
            self.use_talib = True
            self.talib = talib
        except ImportError:
            print("TA-Lib not found. Using Pandas fallback.")
            self.use_talib = False

    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Ensure we have standard names
        # Expects: Open, High, Low, Close, Volume
        
        if self.use_talib:
            df['RSI'] = self.talib.RSI(df['Close'].values, timeperiod=14)
            df['MACD'], df['MACD_signal'], _ = self.talib.MACD(df['Close'].values)
            df['ATR'] = self.talib.ATR(df['High'].values, df['Low'].values, df['Close'].values, timeperiod=14)
            upper, middle, lower = self.talib.BBANDS(df['Close'].values, timeperiod=20)
            df['BB_Upper'] = upper
            df['BB_Lower'] = lower
            sma = middle
        else:
            # Pandas Fallback
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df['Close'].ewm(span=12, adjust=False).mean()
            exp2 = df['Close'].ewm(span=26, adjust=False).mean()
            df['MACD'] = exp1 - exp2
            df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
            
            # ATR (Simple approximation)
            high_low = df['High'] - df['Low']
            high_close = np.abs(df['High'] - df['Close'].shift())
            low_close = np.abs(df['Low'] - df['Close'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = np.max(ranges, axis=1)
            df['ATR'] = true_range.rolling(14).mean()
            
            # BBands
            sma = df['Close'].rolling(window=20).mean()
            rstd = df['Close'].rolling(window=20).std()
            df['BB_Upper'] = sma + 2 * rstd
            df['BB_Lower'] = sma - 2 * rstd
        
        # Additional Technicals (Manual Implementation for Robustness)
        # BB Width
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / sma
        
        # ADX (Simple Approximation if ta-lib missing)
        # ADX requires TR, +DM, -DM
        if self.use_talib:
            df['ADX'] = self.talib.ADX(df['High'].values, df['Low'].values, df['Close'].values, timeperiod=14)
        else:
            # Manual ADX
            plus_dm = df['High'].diff()
            minus_dm = df['Low'].diff()
            plus_dm[plus_dm < 0] = 0
            minus_dm[minus_dm > 0] = 0
            minus_dm = minus_dm.abs()
            
            tr = df['ATR'] # We calculated ATR earlier
            
            # Smoothed
            def smooth(x, n=14): return x.ewm(alpha=1/n, adjust=False).mean()
            
            plus_di = 100 * smooth(plus_dm) / tr
            minus_di = 100 * smooth(minus_dm) / tr
            dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
            df['ADX'] = smooth(dx)

        return df.dropna()

class MicrostructureFeatures:
    """
    Features capturing market microstructure and liquidty dynamics.
    """
    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Volume Pressure (Vol Skew)
        # Where did close happen relative to High/Low?
        # (Close - Low) - (High - Close) / (High - Low)
        # Range -1 to 1. Multiplied by Log Volume
        range_hl = df['High'] - df['Low']
        range_hl = range_hl.replace(0, 0.01) # Avoid div 0
        
        pos = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / range_hl
        df['Vol_Pressure'] = pos * np.log1p(df['Volume'])
        
        # 2. Corwin-Schultz Spread Estimator ( simplified HIGH-LOW estimator)
        # S = 2(exp(alpha) - 1) / (1 + exp(alpha))
        # This is complex to implement exactly without High/Low sequences.
        # Capability Proxy: (High - Low) / Volume
        # Representing "Cost per unit volume" roughly (Illiquidity)
        df['Illiquidity'] = (df['High'] - df['Low']) / (df['Volume'] + 1)
        
        return df



class SemanticFeatureExtractor:
    """
    Extracts semantic features from text using FinBERT.
    Reduces dimensionality using PCA.
    """
    def __init__(self, model_name="ProsusAI/finbert", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading FinBERT on {self.device}...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.pca = None

    def get_embeddings(self, texts: List[str], batch_size=32) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        Uses the [CLS] token from the last hidden state.
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Shape: (batch_size, hidden_size)
                # Use pooler_output or last_hidden_state[:, 0, :]
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_embeddings.append(embeddings)
                
        if not all_embeddings:
            return np.array([])
            
        return np.vstack(all_embeddings)

    def fit_pca(self, embeddings: np.ndarray, n_components=10):
        """
        Fit PCA to reduce dimensionality.
        """
        if len(embeddings) < n_components:
            n_components = len(embeddings)
        self.pca = PCA(n_components=n_components)
        self.pca.fit(embeddings)

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings and reduce dimensions using fitted PCA.
        """
        embeddings = self.get_embeddings(texts)
        if self.pca is None:
            raise ValueError("PCA not fitted. Call fit_pca first.")
        return self.pca.transform(embeddings)

    def process_daily_news(self, news_df: pd.DataFrame, n_components=10) -> pd.DataFrame:
        """
        Process a DataFrame containing 'publishedAt' and 'title'.
        Returns daily averaged vectors.
        """
        if news_df.empty:
            return pd.DataFrame()
            
        # Generate raw embeddings
        print("Generating embeddings...")
        embeddings = self.get_embeddings(news_df['title'].tolist())
        
        # Fit PCA if not fitted (or refit? usually fit on training set, but here we do simple pipeline)
        if self.pca is None:
            self.fit_pca(embeddings, n_components)
            
        reduced_embeddings = self.pca.transform(embeddings)
        
        # Create DataFrame with dates
        # Ensure date format
        dates = pd.to_datetime(news_df['publishedAt']).dt.date
        
        embedding_cols = [f'news_emb_{i}' for i in range(reduced_embeddings.shape[1])]
        emb_df = pd.DataFrame(reduced_embeddings, columns=embedding_cols)
        emb_df['date'] = dates.values
        
        # Group by date and mean
        daily_features = emb_df.groupby('date').mean()
        return daily_features
