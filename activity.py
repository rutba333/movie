# main.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from colorama import init, Fore, Style
import sys
import time
import tty

# Initialize colorama
init(autoreset=True)

# Load and preprocess the dataset
def load_data(file_path="movie_db_1000.csv"):
    try:
        df = pd.read_csv(file_path)
        df['combined_features'] = df['Genre'].fillna('') + ' ' + df['Overview'].fillna('')
        return df
    except FileNotFoundError:
        print(Fore.RED + f"Error: The file '{file_path}' was not found.")
        exit()

Movies_df = load_data()

# Vectorize the combined features and compute cosine similarity
tfidf_vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf_vectorizer.fit_transform(Movies_df['combined_features'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
# List all unique genres
def list_genres(df):
    all_genres = set()
    for genre_list in df['Genre'].dropna():
        for genre in genre_list.split('|'):
            all_genres.add(genre)
    return sorted(list(all_genres))

# Recommend movie function
def recommend(genre, mood, rating_req, top_n=5):
    """Generates movie recommendations based on genre, mood, and rating."""
    filtered_df = Movies_df.copy()

    # 1. Filter by Genre
    if genre:
        filtered_df = filtered_df[filtered_df['Genre'].str.contains(genre, case=False, na=False)]

    # 2. Filter by Rating
    if rating_req:
        filtered_df = filtered_df[filtered_df['IMDB_Rating'] >= rating_req]

    # Handle case where filtering leaves no movies
    if filtered_df.empty:
        return "No suitable movie recommendations found."

    # 3. Randomize the order for diverse recommendations
    filtered_df = filtered_df.sample(frac=1, random_state=42).reset_index(drop=True)

    recommendations = []
    # 4. Filter by Mood/Sentiment
    for index, row in filtered_df.iterrows():
        # Get sentiment polarity for overview
        overview = str(row['Overview'])
        if overview:
            sentiment_polarity = TextBlob(overview).sentiment.polarity
        else:
            sentiment_polarity = 0.0

        # Check if sentiment matches the 'mood' (Positive/Negative) criteria
        # Mood check: If mood is 'Positive', polarity should be > 0.1
        # If mood is 'Negative', polarity should be < -0.1
        # If mood is 'Neutral' or empty, any polarity is fine.
        is_positive = sentiment_polarity > 0.1
        is_negative = sentiment_polarity < -0.1

        # Criteria for inclusion
        if mood == 'Positive' and is_positive:
            recommendations.append((row['Title'], sentiment_polarity, row['IMDB_Rating']))
        elif mood == 'Negative' and is_negative:
            recommendations.append((row['Title'], sentiment_polarity, row['IMDB_Rating']))
        elif mood == 'Neutral' or not mood:
            # For Neutral or no mood, we just take the movie
            recommendations.append((row['Title'], sentiment_polarity, row['IMDB_Rating']))

        if len(recommendations) >= top_n:
            break

    if recommendations:
        return recommendations
    else:
        return "No suitable movie recommendations found."

# Display recommendations
def display_recommendations(recs, name):
    """Displays the list of movie recommendations."""
    print(Fore.YELLOW + f"\n*** Enumerated Movie Recommendations for {name}: ***")
    
    if isinstance(recs, str):
        print(Fore.RED + recs)
        return

    for i, (title, polarity, rating) in enumerate(recs, 1):
        # Determine sentiment word based on polarity
        if polarity > 0.1:
            sentiment = Fore.GREEN + "Positive"
        elif polarity < -0.1:
            sentiment = Fore.RED + "Negative"
        else:
            sentiment = Fore.BLUE + "Neutral"

        print(f"{i}. {Fore.CYAN}{title}{Style.RESET_ALL} (IMDB: {rating}) | Sentiment: {sentiment}")

# Small processing animation
def processing_animation(text):
    """Shows a simple animation while processing."""
    sys.stdout.write(text)
    sys.stdout.flush()
    time.sleep(0.3)

# Main recommendation flow
def handle_recommendation_flow():
    """Manages the interactive movie recommendation process."""
    print(Fore.BLUE + "\n*** Let's find the perfect movie for you! ***")

    # 1. Get genre input
    genres = list_genres(Movies_df)
    print(Fore.GREEN + "\nAvailable Genres (choose one or press 's' to skip):")
    
    # Print genres in columns
    cols = 5
    for i, genre in enumerate(genres):
        print(Fore.CYAN + f"{i+1}. {genre.ljust(15)}", end="")
        if (i + 1) % cols == 0:
            print() # Newline every 'cols' genres
    print() # Final newline

    genre_input = input(Fore.YELLOW + "Enter genre number or name: ").strip().lower()
    
    selected_genre = None
    if genre_input.isdigit():
        try:
            index = int(genre_input) - 1
            if 0 <= index < len(genres):
                selected_genre = genres[index]
        except ValueError:
            pass
    
    if not selected_genre and genre_input in [g.lower() for g in genres]:
        selected_genre = genres[[g.lower() for g in genres].index(genre_input)]
    
    if selected_genre:
        print(Fore.GREEN + f"Selected Genre: {selected_genre}")
    elif genre_input != 's':
        print(Fore.RED + "Invalid genre choice. Proceeding without a specific genre.")


    # 2. Get mood input
    mood = input(Fore.YELLOW + "How do you feel today? (Positive/Negative/Neutral or skip 's'): ").strip().lower()
    
    # Process mood input and perform sentiment analysis (simplified check)
    processing_animation(Fore.BLUE + "\nProcessing animation while analyzing mood")
    
    # 3. Get rating input
    rating = None
    while True:
        rating_input = input(Fore.YELLOW + "\nEnter minimum IMDB rating (1.0-9.9) or skip ('s'): ").strip().lower()
        if rating_input == 's':
            break
        try:
            rating_value = float(rating_input)
            if 1.0 <= rating_value <= 9.9:
                rating = rating_value
                break
            else:
                print(Fore.RED + "Rating must be between 1.0 and 9.9. Try again.")
        except ValueError:
            print(Fore.RED + "Invalid input. Please enter a number or 's'. Try again.")

    # 4. Generate and display recommendations
    processing_animation(Fore.BLUE + "\nProcessing animation while finding movies")
    
    # Call the recommendation function
    recs = recommend(selected_genre, mood, rating, top_n=5)
    
    # Display the results
    display_recommendations(recs, name)

# Main program
if __name__ == '__main__':
    print(Fore.YELLOW + "\nWelcome to your Personal Movie Recommendation Assistant!🍿")
    name = input(Fore.GREEN + "What's your name? ").strip()
    print(Fore.GREEN + f"Great to meet you, {name}!")

    while True:
        handle_recommendation_flow()
        
        # Ask for more recommendations
        action = input(Fore.YELLOW + "\nWould you like more recommendations? (yes/no): ").strip().lower()
        if action in ['no', 'n']:
            print(Fore.GREEN + f"\nThanks for using the assistant, {name}! Goodbye! 👋")
            break
        elif action in ['yes', 'y']:
            print(Fore.CYAN + "Great! Let's find some more movies.")
        else:
            print(Fore.RED + "Invalid choice. Exiting.")
            break