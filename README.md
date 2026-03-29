**Stock Market Price Predictor (GAN with Sentiment Analysis)**

**Overview**

This project is a stock market price prediction system that combines Generative Adversarial Networks (GAN) and sentiment analysis. It uses historical stock data along with textual sentiment to improve prediction accuracy. The backend is implemented using FastAPI.  

**Features**

Stock price prediction using GAN

Sentiment analysis using transformer-based models

FastAPI-based REST API

Data preprocessing and model training pipeline

Integration of financial data and NLP

**Technologies Used**

Backend

    Python

    FastAPI

Machine Learning and Deep Learning

    PyTorch
    Hugging Face Transformers
Data Processing

    Pandas
    NumPy
**Libraries Used**


The following libraries are used in the project:

    fastapi
    uvicorn
    pandas
    numpy
    torch
    torch.nn
    torch.optim
    torch.utils.data
    transformers
    yfinance
    requests
    json
    os
    
**APIs Used**

    Yahoo Finance API
    Accessed using the yfinance library
    Used for fetching historical stock price data
    Hugging Face Transformers
    Used for sentiment analysis
    Includes AutoModelForSequenceClassification, AutoTokenizer, and pipeline
    Core Modules
    GAN Model

File: gan_model.py

**Includes:**


    Generator
    Discriminator
    train_gan function
    Sentiment Analysis

File: sentiment_analysis.py
**Includes:**

    analyze_sentiment function
**Project Structure**

    StockMarketPricePredictor/
    │── main.py or app.py
    │── gan_model.py
    │── sentiment_analysis.py
    │── static/
    │── data/
    │── models/
    │── requirements.txt
    │── README.md

**Installation and Setup**
Clone the repository
    
    git clone https://github.com/PrabhavStudent/StockMarketPricePredictor.git

    cd StockMarketPricePredictor
    Install dependencies
    pip install -r requirements.txt
    Run the application
    uvicorn main:app --reload
    API Endpoints
    
**Example endpoints:**

    GET /predict?stock=RELIANCE
    Returns predicted stock prices

    GET /sentiment?query=stock news
    Returns sentiment analysis results

**How It Works**

Fetch stock data using yfinance

Preprocess the data using pandas and numpy

Train GAN model using PyTorch

Perform sentiment analysis using transformers

Combine results to generate predictions

**Disclaimer**

This project is for educational purposes only. Stock market predictions are not guaranteed and involve financial risk.

**Author**

Prabhav Singh

GitHub: https://github.com/PrabhavStudent

License

This project is open-source and available under the MIT License.
