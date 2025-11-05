import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
import random
import os

# -------------------- SIMILARITY MATRIX --------------------
def build_genre_cosine_similarity_matrix(movies_csv_path, num_movies):
    movies_df = pd.read_csv(movies_csv_path)
    movies_df = movies_df[movies_df['movieId'] < num_movies].reset_index(drop=True)

    id_to_idx = dict(zip(movies_df['movieId'], movies_df.index))

    # One-hot encode genres
    movies_df['genres'] = movies_df['genres'].apply(
        lambda x: x.split('|') if x != '(no genres listed)' else []
    )
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(movies_df['genres'])

    # Compute cosine similarity between genre vectors
    genre_sim = cosine_similarity(genre_matrix)

    # Expand to full matrix shape (num_movies x num_movies)
    sim_matrix_full = np.zeros((num_movies, num_movies))
    for orig_i, mat_i in id_to_idx.items():
        for orig_j, mat_j in id_to_idx.items():
            sim_matrix_full[orig_i, orig_j] = genre_sim[mat_i, mat_j]

    return sim_matrix_full.astype(np.float32)

# -------------------- FEEDBACK CORRECTION --------------------
def correct_distribution(p_t, feedback, last_item, sim_matrix, beta):
    weights = np.exp(beta * feedback * sim_matrix[last_item])
    corrected = p_t * weights
    return corrected / corrected.sum()

# -------------------- VALIDATION --------------------
def autoregressive_validation(model, full_sequences, sim_matrix, seq_length=10, steps=5, top_k=10):
    top_k_hits = 0
    feedback_hits = 0
    total = 0

    for user_id, movie_list in full_sequences:
        if len(movie_list) <= seq_length + steps:
            continue

        # Ground truth: after the initial window, what the user actually watched
        true_sequence = movie_list[seq_length:seq_length + steps]

        # Start from real history
        current_sequence = movie_list[:seq_length].copy()

        for step in range(steps):
            user_tensor = np.array([user_id])
            input_tensor = np.array([current_sequence[-seq_length:]])

            # Predict next movie
            p_t = model.predict([user_tensor, input_tensor], verbose=1)[0]
            # p_t = tf.nn.softmax(p_t / TEMPERATURE).numpy()
            last_item = current_sequence[-1]
            feedback = random.uniform(*FEEDBACK_RANGE)
            p_corrected = correct_distribution(p_t, feedback, last_item, sim_matrix, BETA)

            # pred = np.random.choice(range(num_movies), p=p_corrected)
            pred = np.argmax(p_corrected)
            top_k_preds = np.argsort(p_corrected)[::-1][:top_k]

            # Compare prediction with the real movie the user watched at this position
            true_next = true_sequence[step]

            if true_next in top_k_preds:
                top_k_hits += 1

            sim = sim_matrix[last_item, pred]
            if (feedback > 0 and sim >= 0.5) or (feedback < 0 and sim < 0.5):
                feedback_hits += 1

            # Autoregressive update: append model prediction to sequence
            current_sequence.append(pred)
            total += 1

    return top_k_hits / total, feedback_hits / total


# -------------------- CONFIG --------------------
MOVIES_CSV_PATH = '../data/movielens/movies.csv'
RATINGS_CSV_PATH = '../data/movielens/ratings.csv'
# MODEL_PATH = '../saved_files/lstm_rec_sys_reduced_data.h5'
MODEL_PATH = '../saved_files/rec_sys_reduced_data.h5'
SIM_MATRIX_SAVE_PATH = '../saved_files/genre_similarity_matrix.npy'

SEQ_LENGTH = 10
TOP_K = 10
STEPS = 5
BETA = 1
TEMPERATURE = 0.2
FEEDBACK_RANGE = (-1, 1)
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# -------------------- MAIN --------------------
print("Loading trained model...")
model = load_model(MODEL_PATH)

# print("Building similarity matrix...")
# sim_matrix =build_genre_cosine_similarity_matrix(MOVIES_CSV_PATH, num_movies)
# np.save(SIM_MATRIX_SAVE_PATH, sim_matrix)
# print(f"Similarity matrix saved to: {SIM_MATRIX_SAVE_PATH}")
sim_matrix = np.load('../saved_files/genre_similarity_matrix.npy')

print("Loading and processing ratings...")
ratings = pd.read_csv(RATINGS_CSV_PATH)
ratings = ratings.sort_values(['userId', 'timestamp'])

# Filter top users and movies (same as training)
top_users = ratings['userId'].value_counts().head(1000).index
ratings = ratings[ratings['userId'].isin(top_users)]
top_movies = ratings['movieId'].value_counts().head(100).index
ratings = ratings[ratings['movieId'].isin(top_movies)]

ratings['userId'],  user_index  = pd.factorize(ratings['userId'])
ratings['movieId'], movie_index = pd.factorize(ratings['movieId'])
num_users, num_movies = len(user_index), len(movie_index)   # TO DO: CHECK THE ID MOVIE MAPPING (MUST BE THE SAME OF TRAINING)

# Rebuild full movie sequences per user
user_groups = ratings.groupby('userId')['movieId'].apply(list)
full_sequences = []
for user_id, movie_list in user_groups.items():
    if len(movie_list) > SEQ_LENGTH + STEPS:
        full_sequences.append((user_id, movie_list))

print(f"Total sequences for autoregressive validation: {len(full_sequences)}")

print("Running autoregressive validation...")
topk_acc, feedback_acc = autoregressive_validation(
    model=model,
    full_sequences=full_sequences[:100],
    sim_matrix=sim_matrix,
    seq_length=SEQ_LENGTH,
    steps=STEPS,
    top_k=TOP_K
)

print(f"\n🎯 Top-{TOP_K} Accuracy: {topk_acc:.4f}")
print(f"✅ Feedback Accuracy: {feedback_acc:.4f}")
