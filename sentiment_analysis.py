from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import requests

finbert_model_name = "yiyanghkust/finbert-tone"
tokenizer = AutoTokenizer.from_pretrained(finbert_model_name)
model = AutoModelForSequenceClassification.from_pretrained(finbert_model_name)
sentiment_analyzer = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

def fetch_live_indian_news():
    api_key = "9ed2267c07e545cca54716c49a47a069"
    url = ("https://newsapi.org/v2/top-headlines?"
           "country=in&"
           "category=business&"
           f"apiKey={api_key}")

    try:
        response = requests.get(url)
        print(f"News API response status code: {response.status_code}")
        response.raise_for_status()
        data = response.json()
        print(f"News API response data: {data}")
        articles = data.get("articles", [])
        headlines = [article["title"] for article in articles if "title" in article]
        return headlines
    except Exception as e:
        print(f"Error fetching live news: {e}")
        return [
            "Indian stock market hits record high amid economic recovery",
            "Reliance Industries announces new energy project",
            "Government plans new reforms to boost manufacturing sector",
        ]
    return [
            "Indian stock market hits record high amid economic recovery",
            "Reliance Industries announces new energy project",
            "Government plans new reforms to boost manufacturing sector",
        ]
def analyze_sentiment(news_headlines):
    results = sentiment_analyzer(news_headlines)
    return results

if __name__ == "__main__":
    headlines = fetch_live_indian_news()
    sentiments = analyze_sentiment(headlines)
    for headline, sentiment in zip(headlines, sentiments):
        print(f"Headline: {headline}")
        print(f"Sentiment: {sentiment}")
        print()
