import yfinance as yf
import pandas as pd


def load_nifty_index(period: str = "10y") -> pd.DataFrame:
    """
    Load NIFTY 50 historical OHLCV data.

    Returns:
        DataFrame with columns:
        [Date, Open, High, Low, Close, Volume]
    """

    df = yf.download("^NSEI", period=period, progress=False)

    if df is None or df.empty:
        raise ValueError("Failed to load NIFTY 50 data")

    df.reset_index(inplace=True)

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    df = df[required_cols]

    return df
