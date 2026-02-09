import numpy as np
import pandas as pd


def add_candlestick_features(df):
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    open_ = df['Open'].astype(float)
    close_ = df['Close'].astype(float)
    high_ = df['High'].astype(float)
    low_ = df['Low'].astype(float)

    df['return_1d'] = close_.pct_change()
    df['volatility'] = df['return_1d'].rolling(20).std()

    df['MA20'] = close_.rolling(20).mean()
    df['trend_strength'] = (close_ - df['MA20']) / df['MA20']

    price_range = (high_ - low_).replace(0, np.nan)

    df['body_ratio'] = (close_ - open_).abs() / price_range
    df['upper_wick_ratio'] = (high_ - np.maximum(open_, close_)) / price_range
    df['lower_wick_ratio'] = (np.minimum(open_, close_) - low_) / price_range

    df['bullish'] = (close_ > open_).astype(int)

    df['sideways'] = (df['trend_strength'].abs() < 0.02).astype(int)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    return df
