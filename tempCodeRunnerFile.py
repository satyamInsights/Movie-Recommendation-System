import numpy as np 
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Load dataset (IMPORTANT FIX)
df = pd.read_csv('C:/Users/satya/Downloads/movies_metadata.csv', low_memory=False)

print(df.head())
print('columns:', df.columns)
df.info()
print(df.shape)
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)
print("After removing duplicates :", df.shape)

# Select columns
df = df[['title','overview','genres','tagline','vote_average','popularity']]

print(df.head())
print(df.isnull().sum())

# Drop rows where title is missing
df = df.dropna(subset=['title']).reset_index(drop=True)

# Fill missing values 
df['overview'] = df['overview'].fillna('')
df['tagline'] = df['tagline'].fillna('')
df['genres'] = df['genres'].fillna('')

print("\nAfter cleaning:")
print(df.isnull().sum())

# DEBUG check
print("Sample genres:", df.loc[0,'genres'])

# SAFE GENRES CONVERSION (MAIN FIX)
import ast

def convert(x):
    try:
        if isinstance(x, str) and x.strip() != "":
            data = ast.literal_eval(x)
            if isinstance(data, list):
                return " ".join([i['name'] for i in data if 'name' in i])
        return ""
    except:
        return ""

df['genres'] = df['genres'].apply(convert)

print("\nAfter genre conversion:")
print(df.head())

# Create tags column
df['tags'] = df['overview'] + " " + df['genres'] + " " + df['tagline']

print("\nFinal Data:")
print(df[['title','tags']].head())

print(df.loc[1,'tags'])

# using NLP 
import nltk 
from nltk.corpus import stopwords 
from nltk.stem import WordNetLemmatizer 
import re 
nltk.download('stopwords')
nltk . download ('wordnet')

#  objects creating in ML 
stop_words = set(stopwords.words('english'))
lemmatizer=WordNetLemmatizer()

def process_text(text):
    # lower case
    text = str(text).lower()
    
    # remove punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # tokenize
    words = text.split()
    
    # remove stopwords
    words = [word for word in words if word not in stop_words]
    
    # lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]
    
    # join back
    return " ".join(words)

df['tags']=df['tags'].apply(process_text)
print(df.loc[1,'tags'])

df = df.reset_index(drop=True)
print(df)
indices = pd.Series(df.index , index = df['title']).drop_duplicates()

#  vectorization 

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features = 50000,ngram_range=(1,2), stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['tags'])
print(tfidf_matrix)

from sklearn.metrics.pairwise import cosine_similarity

def recommended (title , n=10):
    if title not in indices :
        return['Movie not found']
    idx = indices[title]
    sim_score = cosine_similarity(tfidf_matrix[idx] , tfidf_matrix) .flatten() 
    similar_idx = sim_score.argsort()[::-1][1:n+1]
    return df['title'].iloc[similar_idx].tolist()

print(recommended('Avenger'))

import pickle

pickle.dump(tfidf_matrix,open('tkidf_matrix.pkl','wb'))

pickle.dump(indices,open('indices.pkl','wb'))

df.to_pickle('df.pkl')

pickle.dump(tfidf,open('tfidf.pkl','wb'))

