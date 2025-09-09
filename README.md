#Movie Recommendation System

This project is content-based and collaborative movie recommendation system built using python. If you like a movie and want to have fun watching similar type of movies that you like, this can help you in suggesting them.

##content based recommendation system 

##Features
- Loads and merges TMDB movies and credits datasets
- handles missing values with ''
- Extract features from JSON like data(genres,keywords,etc..)
- Builds a combined column called tag that mixes every column
- used TF-IDF Vectorizer to convert text into vectors
- Cosine similarity to see similarity between the movies
- Recommend Top 5 most similar movies

##Example
Enter name of the movie that u liked most : inception
Top Recommendations for 'Inception':
The Dark Knight Rises
Interstellar
The Prestige
The Dark Knight
Man of Steel 

##collaborative recommendation system
This is based on movie ratings and popularity but not on content

##features
- uses vote_average and vote_count in the TMDB dataset.
- cosine similarity is calculated between movies and returns top 5 movies.

##Example
Enter name of the movie that you liked most: Inception
Recommended movies (collaborative filtering):
Avatar
The Dark Knight
Interstellar
The Avengers
The Dark Knight Rises

##Installation
- clone this repository:
'''bash
git clone https://github.com/Jayanth274/Club-Proj.git
- install required libraries
pip install pandas scikit-learn
- place datasets(tmdb_5000_movies.csv and tmdb_5000_credits.csv) in the same project folder
- run the script

##Tech stack
- python
- pandas
- Scikit_learn(TF-IDF Vectorizer, cosine similarity)