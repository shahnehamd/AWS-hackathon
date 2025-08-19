# generate_data.py
import pandas as pd
import random
from faker import Faker
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize Faker for generating text
fake = Faker()

# Initialize VADER for sentiment scoring
analyzer = SentimentIntensityAnalyzer()

def generate_mock_sentiment_data(ticker, num_records):
    """
    Generates a large mock dataset of social media posts and their sentiments.
    """
    data = []
    
    # Define topics to generate text around for realism
    topics = [
        f"{ticker} just announced a new product. So excited!",
        f"I'm worried about {ticker}'s stock performance.",
        f"The customer service at {ticker} is terrible.",
        f"{ticker}'s new strategy seems very promising.",
        f"Thinking of buying more {ticker} shares.",
        f"The competition is catching up to {ticker}.",
        f"Great quarter for {ticker}, they beat expectations.",
        f"The recent layoff at {ticker} is a bad sign.",
        f"A lot of positive talk about {ticker} today.",
        f"Negative press for {ticker} is a concern.",
        f"Not sure how to feel about {ticker} right now."
    ]

    for _ in range(num_records):
        post = random.choice(topics) + " " + fake.sentence(nb_words=10)
        score = analyzer.polarity_scores(post)['compound']
        
        data.append({
            'ticker': ticker,
            'post': post,
            'sentiment_score': score
        })
    
    df = pd.DataFrame(data)
    return df

# Define the number of records and company tickers
NUM_RECORDS = 50000 
companies = ["AMZN", "TSLA", "GOOG", "AAPL", "MSFT"]

# Generate and save the dataset for each company
print("Generating large dataset...")
all_data = []
for company in companies:
    df_company = generate_mock_sentiment_data(company, NUM_RECORDS)
    all_data.append(df_company)

# Combine all dataframes and save to a single CSV file
final_df = pd.concat(all_data, ignore_index=True)
final_df.to_csv("sentiment_dataset.csv", index=False)
print("Dataset 'sentiment_dataset.csv' created successfully.")