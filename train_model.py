import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

def wordopt(text):
    text = str(text).lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W", " ", text) 
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)    
    return text

print("Loading True and Fake datasets...")
df_fake = pd.read_csv("Fake.csv")
df_true = pd.read_csv("True.csv")

# Add classes: Fake is 0, True is 1
df_fake["class"] = 0
df_true["class"] = 1

print("Merging and shuffling datasets...")
# We can just use the 'text' column to match what the view expects
df = pd.concat([df_fake[["text", "class"]], df_true[["text", "class"]]], axis=0).reset_index(drop=True)
# Shuffle the data
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Applying text preprocessing (wordopt). This may take a minute...")
df["text"] = df["text"].apply(wordopt)

print("Vectorizing text data...")
vectorization = TfidfVectorizer()
x = df["text"]
y = df["class"]

# Splitting data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

print("Fitting the vectorizer...")
xv_train = vectorization.fit_transform(x_train)

print("Training Logistic Regression model...")
LR = LogisticRegression()
LR.fit(xv_train, y_train)

print("Evaluating model...")
xv_test = vectorization.transform(x_test)
score = LR.score(xv_test, y_test)
print(f"Model accuracy on test set: {score * 100:.2f}%")

print("Saving model and vectorizer to mainapp folder...")
with open("mainapp/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorization, f)
    
with open("mainapp/model.pkl", "wb") as f:
    pickle.dump(LR, f)
    
print("Training complete! New models have been saved.")
