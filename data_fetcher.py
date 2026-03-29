import yfinance as yf
import pandas as pd

def fetch_stock_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period, interval=interval)
    return hist

if __name__ == "__main__":
    df = fetch_stock_data("RELIANCE.NS")
    print(df.head())