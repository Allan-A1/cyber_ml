import numpy as np
import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import torch
from transformers import BertTokenizer, BertModel
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression

# Load data - UPDATE THIS PATH TO YOUR DATASET
df = pd.read_csv('C:\\Users\\allan\\Downloads\\archive (2)\\cyberbullying_tweets.csv')

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Cleaning text...")
df['clean_text'] = df['tweet_text'].apply(clean_text)

# Split data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# BERT Setup
print("Setting up BERT...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased').to(device)

# Get BERT embeddings
def get_bert_embeddings(texts, batch_size=32):
    embeddings = []
    for i in range(0, len(texts), batch_size):
        if i % 100 == 0:
            print(f"Processing batch {i}/{len(texts)}...")
        batch = texts[i:i+batch_size]
        inputs = bert_tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = bert_model(**inputs)
        embeddings.extend(outputs.last_hidden_state[:, 0, :].cpu().numpy())
    return np.array(embeddings)

print("Extracting BERT embeddings for training data...")
train_embeddings = get_bert_embeddings(train_df['clean_text'].tolist())

print("Extracting BERT embeddings for test data...")
test_embeddings = get_bert_embeddings(test_df['clean_text'].tolist())

# Encode labels
print("Encoding labels...")
label_encoder = LabelEncoder()
train_labels = label_encoder.fit_transform(train_df['cyberbullying_type'])
test_labels = label_encoder.transform(test_df['cyberbullying_type'])

# Train classifier
print("Training LogisticRegression classifier...")
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(train_embeddings, train_labels)

# Evaluate
preds = clf.predict(test_embeddings)
print("\nAccuracy:", accuracy_score(test_labels, preds))
print("\nClassification Report:")
print(classification_report(test_labels, preds, target_names=label_encoder.classes_))

# Save both models
print("\nSaving models...")
with open('cyberbullying_classifier.pkl', 'wb') as f:
    pickle.dump(clf, f)
print("✓ Saved classifier to cyberbullying_classifier.pkl")

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("✓ Saved label encoder to label_encoder.pkl")

print("\n✅ Training complete! Both models saved successfully.")
