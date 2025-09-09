import pandas as pd
import ast # abstract string trees
from sklearn.feature_extraction.text import TfidfVectorizer #used for converting strings to numbers
from sklearn.metrics.pairwise import cosine_similarity #checking similarity

# reading datasets
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

'''print("movies shape : ", movies.shape)
print("credits shape : ", credits.shape)'''

#merging both datasets
df = movies.merge(credits)

#another way to merge and to remove duplicate
'''df = movies.merge(credits, left_on = "id", right_on = "movie_id")
df.drop(columns = ["movie_id"], inplace = True)
print(df.head(5))'''
#print(df.columns)

# keeping columns which are required in dataframe
columns_to_recommend = ['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']
df = df[columns_to_recommend]

# handling missing data with ''
for col in ['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']:
    df[col] = df[col].fillna('')

#converting strings to real python objects 
def conversion(keys):
    Pkeys = []
    try:
        for i in ast.literal_eval(keys):
            Pkeys.append(i['name'])
        return Pkeys
    except:
        pass
    return Pkeys

for col in ['genres', 'keywords', 'cast', 'crew']:
    df[col] = df[col].apply(conversion)

#building tags for recommendation
def building_tags(words):
    if isinstance(words, list):
        return " ".join([word.replace(" ", "") for word in words])
    return ' '

for col in ['genres', 'keywords', 'cast', 'crew']:
    df[col] = df[col].apply(building_tags)

df['tags'] = (df['overview'] + " " + df['genres'] + " " + df['keywords'] + " " + df['cast'] + " " + df['crew'])
df['tags'] = df['tags'].str.lower()

#collaborative filtering 
ranking_matrix = movies[['id', 'vote_average', 'vote_count']].fillna(0).set_index('id')
item_similarity = cosine_similarity(ranking_matrix.values, ranking_matrix.values)
item_similarity_df = pd.DataFrame(item_similarity, index=movies['title'], columns=movies['title'])

# converting strings to numbers
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
vectors = tfidf.fit_transform(df['tags']).toarray()

#calculating similarity 
similarity = cosine_similarity(vectors)

#recommendation(content based)
def recommendation_content_based(movie_title, df, similarity_matrix):
    if movie_title not in df['title'].values:
        print("Movie not found in data base")
        return []
    idx = df[df['title'] == movie_title].index[0]
    similarity_scores = list(enumerate(similarity_matrix[idx]))

    def get_score(item):
        return item[1]
    similarity_scores = sorted(similarity_scores, key=get_score, reverse=True)
    top_movies = similarity_scores[1:6]
    
    print(f"Top content-based recommendations for '{movie_title}':")
    for i in top_movies:
        print(df.iloc[i[0]].title)

#recommendation collaborative filtering 
def recommend_collaborative(movie_title, top):
    if movie_title not in item_similarity_df.columns:
        print("Movie not found in dataset")
        return []
    similarity_scores = item_similarity_df[movie_title].sort_values(ascending=False)
    top_movies = similarity_scores[1:top+1]
    return top_movies.index.tolist()  

# Main program starts here

top = 5  # number of recommendations

movie_name = input("enter name of the movie that u liked most : ")

#make every input and data in dataframe to lower to make sure no error occurs
movie_name_lower = movie_name.lower()
title_name_lower = df['title'].str.lower()

#checking if input movie and any movie in data frame matches
if (movie_name_lower in title_name_lower.values):
    actual_name = df.loc[movie_name_lower == title_name_lower, 'title'].values[0]

    recommended_movies = recommend_collaborative(actual_name, top)
    print("\nRecommended movies:")
    for movie in recommended_movies:
        print(movie)

    print()
    recommendation_content_based(actual_name, df, similarity)
else:
    print("Movie not found in database. Please try again")
