from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from typing import List
import pandas as pd
import torch
import os
import numpy as np
from fastapi.staticfiles import StaticFiles

from sentiment_analysis import analyze_sentiment
from gan_model import Generator

app = FastAPI(title="Stock Market Price Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import json

model_path = "StockMarketPricePredictor/models/generator.pth"
scaling_path = "StockMarketPricePredictor/models/price_scaling.json"
generator = Generator(input_size=2, hidden_size=16, output_size=1)
if os.path.exists(model_path):
    generator.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    generator.eval()
else:
    print("Trained model not found. Please train the model first.")

if os.path.exists(scaling_path):
    with open(scaling_path, 'r') as f:
        scaling_params = json.load(f)
    min_price = scaling_params.get('min_price', 0)
    max_price = scaling_params.get('max_price', 1)
else:
    min_price = 0
    max_price = 1

app.mount("/static", StaticFiles(directory="StockMarketPricePredictor/frontend"), name="static")

@app.get("/")
async def serve_frontend():
    return FileResponse("StockMarketPricePredictor/frontend/index.html")

@app.get("/api")
async def root():
    return {"message": "Welcome to the Stock Market Price Predictor API"}

@app.get("/api/stock-data")
async def get_stock_data(ticker: str = Query(..., description="Stock ticker symbol, e.g. RELIANCE.NS")):
    csv_path = "StockMarketPricePredictor/data/random_stock_data.csv"
    if not os.path.exists(csv_path):
        return {"error": "Local stock data file not found."}
    df = pd.read_csv(csv_path)
    if 'Ticker' in df.columns:
        df_filtered = df[df['Ticker'] == ticker]
    else:
        df_filtered = df
    if df_filtered.empty:
        return {"error": "No data found for the given ticker in local data."}
    data = df_filtered.to_dict(orient="records")
    return {"stock_data": data}

@app.get("/api/news-sentiment")
async def news_sentiment():
    headlines = [
        "Q4 results impact: Reliance Industries shares at highest level since October 2024",
        "Reliance Consolidated March 2025 Net Sales at Rs 261,388.00 crore, up 10.51% Y-o-Y",
        "Reliance Standalone March 2025 Net Sales at Rs 132,962.00 crore, down 9.45% Y-o-Y",
        "Government scouts for CMDs for India's biggest power sector firms",
        "RIL Chairman Mukesh Ambani hails Operation Sindoor: ‘Together, we will prevail’",
        "AI tools are dissolving the barriers between dreams and reality, says RIL Chairman Mukesh Ambani"
    ]
    sentiments = analyze_sentiment(headlines)
    results = []
    for h, s in zip(headlines, sentiments):
        result = {
            "headline": h,
            "sentiment": {
                "label": s.get("label", ""),
                "score": float(s.get("score", 0))
            }
        }
        results.append(result)
    return {"news_sentiment": results}

@app.get("/api/predict")
async def predict_stock(ticker: str = Query(..., description="Stock ticker symbol for prediction")):
    seq_len = 10
    noise = torch.randn(1, seq_len, 1)

    headlines = [
        "Q4 results impact: Reliance Industries shares at highest level since October 2024",
        "Reliance Consolidated March 2025 Net Sales at Rs 261,388.00 crore, up 10.51% Y-o-Y",
        "Reliance Standalone March 2025 Net Sales at Rs 132,962.00 crore, down 9.45% Y-o-Y",
        "Government scouts for CMDs for India's biggest power sector firms",
        "RIL Chairman Mukesh Ambani hails Operation Sindoor: ‘Together, we will prevail’",
        "AI tools are dissolving the barriers between dreams and reality, says RIL Chairman Mukesh Ambani"
    ]
    sentiments = analyze_sentiment(headlines)

    # Map sentiment labels to numerical values
    label_to_score = {"Positive": 1.0, "Neutral": 0.0, "Negative": -1.0}
    sentiment_values = [label_to_score.get(s['label'], 0.0) for s in sentiments]

    # Create a sentiment score sequence of length seq_len by repeating or truncating
    sentiment_seq = (sentiment_values * (seq_len // len(sentiment_values) + 1))[:seq_len]
    sentiment_scores = torch.tensor(sentiment_seq, dtype=torch.float32).reshape(1, seq_len, 1)

    generator_input = torch.cat((noise, sentiment_scores), dim=2)
    with torch.no_grad():
        generated_sequence = generator(generator_input).squeeze(0).numpy()
    denormalized_sequence = ((generated_sequence + 1) / 2) * (max_price - min_price) + min_price
    prediction_list = denormalized_sequence.flatten().tolist()
    return {"ticker": ticker, "predicted_prices": prediction_list}

def calculate_sma(data: pd.Series, window: int) -> List[float]:
    return data.rolling(window=window).mean().tolist()

@app.get("/api/sma")
async def get_sma(ticker: str = Query(..., description="Stock ticker symbol, e.g. RELIANCE.NS"),
                  window: int = Query(5, description="Window size for SMA calculation")):
    csv_path = "StockMarketPricePredictor/data/random_stock_data.csv"
    if not os.path.exists(csv_path):
        return {"error": "Local stock data file not found."}
    df = pd.read_csv(csv_path)
    if 'Ticker' in df.columns:
        df_filtered = df[df['Ticker'] == ticker]
    else:
        df_filtered = df
    if df_filtered.empty:
        return {"error": "No data found for the given ticker in local data."}
    if 'Close' not in df_filtered.columns:
        return {"error": "Close price column not found in data."}
    close_prices = df_filtered['Close']
    sma_values = calculate_sma(close_prices, window)
    return {"ticker": ticker, "window": window, "sma": sma_values}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)