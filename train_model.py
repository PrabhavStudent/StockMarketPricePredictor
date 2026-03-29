import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
import os
import json
from gan_model import Generator, Discriminator, train_gan

class StockDataset(Dataset):
    def __init__(self, price_data, sentiment_data, seq_length=60):
        self.price_data = price_data
        self.sentiment_data = sentiment_data
        self.seq_length = seq_length
        self.sequences = self.create_sequences()

    def create_sequences(self):
        sequences = []
        for i in range(len(self.price_data) - self.seq_length):
            price_seq = self.price_data[i:i+self.seq_length]
            sentiment_seq = self.sentiment_data[i:i+self.seq_length]
            combined_seq = np.stack((price_seq, sentiment_seq), axis=1)
            sequences.append(combined_seq)
        return sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx], dtype=torch.float32)

def preprocess_data(df):
    close_prices = df['Close'].values
    min_price = close_prices.min()
    max_price = close_prices.max()
    norm_prices = 2 * (close_prices - min_price) / (max_price - min_price) - 1
    sentiment_scores = np.random.uniform(low=0, high=1, size=len(close_prices))
    norm_sentiments = 2 * sentiment_scores - 1
    return norm_prices, norm_sentiments, min_price, max_price

def save_model(model, path):
    torch.save(model.state_dict(), path)

def save_scaling_params(min_price, max_price, path):
    with open(path, 'w') as f:
        json.dump({'min_price': min_price, 'max_price': max_price}, f)

def main():
    data_dir = "StockMarketPricePredictor/data"
    os.makedirs(data_dir, exist_ok=True)
    stock_csv_path = os.path.join(data_dir, "random_stock_data.csv")

    num_days = 500
    dates = pd.date_range(end=pd.Timestamp.today(), periods=num_days).to_pydatetime().tolist()
    open_prices = np.random.uniform(low=1000, high=2000, size=num_days)
    high_prices = open_prices + np.random.uniform(low=0, high=50, size=num_days)
    low_prices = open_prices - np.random.uniform(low=0, high=50, size=num_days)
    close_prices = low_prices + np.random.uniform(low=0, high=(high_prices - low_prices), size=num_days)
    volumes = np.random.randint(low=100000, high=1000000, size=num_days)

    random_stock_df = pd.DataFrame({
        "Date": dates,
        "Open": open_prices,
        "High": high_prices,
        "Low": low_prices,
        "Close": close_prices,
        "Volume": volumes
    })
    random_stock_df.to_csv(stock_csv_path, index=False)
    print(f"Generated random stock data saved to {stock_csv_path}")

    df = pd.read_csv(stock_csv_path)
    norm_prices, norm_sentiments, min_price, max_price = preprocess_data(df)

    seq_length = 60
    dataset = StockDataset(norm_prices, norm_sentiments, seq_length=seq_length)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    generator = Generator(input_size=2, hidden_size=16, output_size=1)
    discriminator = Discriminator(input_size=2, hidden_size=128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator.to(device)
    discriminator.to(device)

    print("Starting GAN training on random data with sentiment...")
    train_gan(generator, discriminator, dataloader, num_epochs=50, lr_g=0.00001, lr_d=0.0002, device=device)

    model_dir = "StockMarketPricePredictor/models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "generator.pth")
    save_model(generator, model_path)

    scaling_path = os.path.join(model_dir, "price_scaling.json")
    save_scaling_params(min_price, max_price, scaling_path)
    print(f"Model saved to {model_path}")
    print(f"Scaling parameters saved to {scaling_path}")

if __name__ == "__main__":
    main()
