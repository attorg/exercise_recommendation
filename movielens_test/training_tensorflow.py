import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_recommenders as tfrs

################################################################################
# 1. Load MovieLens 100K data and transform into (sequence, next_movie) examples
################################################################################

def build_sequences_movielens(sequence_length=5):
    """
    Returns a tf.data.Dataset of dictionaries:
      {
        "movie_sequence": tf.string[None],  # up to `sequence_length` movie titles
        "next_movie": tf.string            # the movie after that sequence
      }
    """

    # Load the MovieLens 100K ratings dataset
    # Each record has the following keys:
    # {
    #   'movie_title': <tf.Tensor: shape=(), dtype=string>,
    #   'user_id': <tf.Tensor: shape=(), dtype=string>,
    #   'user_rating': <tf.Tensor: shape=(), dtype=float32>,
    #   'timestamp': <tf.Tensor: shape=(), dtype=int64>,
    #   ...
    # }
    ds = tfds.load("movielens/100k-ratings", split="train")

    # Step 1: Collect per-user watch lists in memory.
    # We will group by user_id -> sorted list of (timestamp, movie_title).
    user_history = {}
    for example in tfds.as_numpy(ds):
        user_id = example["user_id"].decode("utf-8")
        movie_title = example["movie_title"].decode("utf-8")
        timestamp = example["timestamp"]
        if user_id not in user_history:
            user_history[user_id] = []
        user_history[user_id].append((timestamp, movie_title))

    # Step 2: Sort each user's watch history by timestamp.
    for user_id in user_history:
        user_history[user_id].sort(key=lambda x: x[0])  # sort by timestamp

    # Step 3: Build sequence examples.
    sequences = []
    for user_id, watch_list in user_history.items():
        # watch_list is a sorted list of (timestamp, movie_title)
        movie_titles = [x[1] for x in watch_list]
        # For each user, produce (movie_sequence, next_movie) pairs
        # We'll do a simple: for i in [0..len-2], create an example from the
        # last `sequence_length` items before i+1, predicting the i+1 item.
        for i in range(len(movie_titles) - 1):
            # Sequence ends at i (exclusive), next_movie is i+1
            seq_start = max(0, i - sequence_length + 1)
            seq = movie_titles[seq_start : i + 1]
            nxt = movie_titles[i + 1]
            sequences.append({
                "movie_sequence": seq,
                "next_movie": nxt
            })

    # Step 4: Convert to a tf.data.Dataset
    # We'll produce variable-length sequences for "movie_sequence".
    ds_sequences = tf.data.Dataset.from_generator(
        lambda: sequences,
        output_signature={
            "movie_sequence": tf.TensorSpec(shape=(None,), dtype=tf.string),
            "next_movie": tf.TensorSpec(shape=(), dtype=tf.string),
        }
    )
    return ds_sequences

# Build the raw sequence dataset
raw_sequences = build_sequences_movielens(sequence_length=5)

# Shuffle, then split into train and test
shuffled = raw_sequences.shuffle(100_000, seed=42, reshuffle_each_iteration=False)
train_size = int(0.8 * 100_000)  # rough guess for number of sequences
train_ds = shuffled.take(train_size).batch(128).prefetch(tf.data.AUTOTUNE)
test_ds = shuffled.skip(train_size).batch(128).prefetch(tf.data.AUTOTUNE)


################################################################################
# 2. Build User (LSTM) and Movie models
################################################################################

class UserModel(tf.keras.Model):
    """
    Converts a sequence of movie titles into a single user embedding via an LSTM.
    """
    def __init__(self, vocab=None, embedding_dim=32):
        super().__init__()
        # We'll use StringLookup to convert movie titles -> integer IDs.
        self.title_lookup = tf.keras.layers.StringLookup(
            vocabulary=vocab, mask_token=None, num_oov_indices=1
        )
        vocab_size = self.title_lookup.vocabulary_size()

        # Embedding layer for each movie ID
        self.embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size, output_dim=embedding_dim
        )
        # LSTM to encode sequence
        self.lstm = tf.keras.layers.LSTM(embedding_dim)

    def call(self, movie_title_sequence):
        """
        movie_title_sequence: shape [batch, seq_length], dtype=string
        """
        # Convert titles to int IDs
        title_ids = self.title_lookup(movie_title_sequence)
        # Embed
        sequence_embeddings = self.embedding(title_ids)
        # LSTM
        user_embedding = self.lstm(sequence_embeddings)
        return user_embedding


class MovieModel(tf.keras.Model):
    """
    Converts a single movie title into a movie embedding.
    """
    def __init__(self, vocab=None, embedding_dim=32):
        super().__init__()
        self.title_lookup = tf.keras.layers.StringLookup(
            vocabulary=vocab, mask_token=None, num_oov_indices=1
        )
        vocab_size = self.title_lookup.vocabulary_size()

        self.embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size, output_dim=embedding_dim
        )

    def call(self, movie_title):
        """
        movie_title: shape [batch], dtype=string
        """
        title_ids = self.title_lookup(movie_title)
        return self.embedding(title_ids)


################################################################################
# 3. Build TFRS retrieval model (LSTM-based user representation)
################################################################################

class NextMoviePredictionModel(tfrs.models.Model):
    def __init__(self, movie_vocab, embedding_dim=32):
        super().__init__()
        self.user_model = UserModel(movie_vocab, embedding_dim)
        self.movie_model = MovieModel(movie_vocab, embedding_dim)

        # FactorizedTopK requires a dataset of candidate movie embeddings
        # We'll build that from the entire vocabulary.
        # We'll create a small tf.data.Dataset that holds *all* possible movie titles.
        all_movies_ds = tf.data.Dataset.from_tensor_slices(movie_vocab).batch(128)
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=all_movies_ds.map(self.movie_model)
            )
        )

    def compute_loss(self, features, training=False):
        # user embedding from the LSTM over movie sequence
        user_embeddings = self.user_model(features["movie_sequence"])
        # positive (next) movie embedding
        positive_movie_embeddings = self.movie_model(features["next_movie"])

        return self.task(
            user_embeddings, positive_movie_embeddings, compute_metrics=not training
        )


################################################################################
# 4. Find movie vocabulary (so we can build the lookup layers)
################################################################################

# We need a vocabulary of all movie titles that appear in the entire dataset.
# We'll gather them from the training set (and test set, which is typically
# overlapped for safety in real scenarios).
unique_titles = set()

for batch in train_ds:
    for titles in batch["movie_sequence"].numpy():
        for t in titles:
            unique_titles.add(t.decode("utf-8"))
    for t in batch["next_movie"].numpy():
        unique_titles.add(t.decode("utf-8"))

for batch in test_ds:
    for titles in batch["movie_sequence"].numpy():
        for t in titles:
            unique_titles.add(t.decode("utf-8"))
    for t in batch["next_movie"].numpy():
        unique_titles.add(t.decode("utf-8"))

movie_vocab = sorted(list(unique_titles))  # a Python list of unique titles


################################################################################
# 5. Instantiate and train the retrieval model
################################################################################

embedding_dim = 32
model = NextMoviePredictionModel(movie_vocab=movie_vocab, embedding_dim=embedding_dim)
model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

# You can rerun build to create the variable shapes
# (helpful in some environments, ensures the layers are built)
model.fit(train_ds, validation_data=test_ds, epochs=3)
model.save('saved_files/lstm_rec_sys_tensorflow.h5')


################################################################################
# 6. Get top-K predictions (1, 5, 10) for a sample batch
################################################################################

@tf.function
def get_top_k_recommendations(movie_sequence, k=10):
    """
    movie_sequence: tf.string shape [batch, seq_len]
    Returns (top_k_titles, top_k_scores)
      where each is shape [batch, k].
    """
    # 1. User embedding
    user_embedding = model.user_model(movie_sequence)  # [batch, dim]

    # 2. Embeddings for all candidate movies
    candidate_titles = tf.constant(movie_vocab)  # shape [num_candidates]
    candidate_embeddings = model.movie_model(candidate_titles)  # [num_candidates, dim]

    # 3. Dot product to get scores
    #    user_embedding:        [batch, dim] -> [batch, 1, dim]
    #    candidate_embeddings:  [num_candidates, dim] -> [1, num_candidates, dim]
    scores = tf.linalg.matmul(
        user_embedding[:, tf.newaxis, :],                  # [batch, 1, dim]
        candidate_embeddings[tf.newaxis, :, :],            # [1, num_candidates, dim]
        transpose_b=True
    )  # => [batch, 1, num_candidates]
    scores = tf.squeeze(scores, axis=1)  # [batch, num_candidates]

    # 4. Top-K
    top_k = tf.math.top_k(scores, k=k)  # returns values, indices
    top_k_indices = top_k.indices  # [batch, k], integer indices into candidate_titles
    top_k_scores = top_k.values   # [batch, k]

    # Map indices back to movie titles
    gathered_titles = tf.gather(candidate_titles, top_k_indices)

    return gathered_titles, top_k_scores

# Let’s test on a small batch from test_ds
for test_batch in test_ds.take(1):
    seq_batch = test_batch["movie_sequence"]  # [batch, seq_len], dtype=string
    next_batch = test_batch["next_movie"]     # [batch], dtype=string

    top1_titles, top1_scores = get_top_k_recommendations(seq_batch, k=1)
    top5_titles, top5_scores = get_top_k_recommendations(seq_batch, k=5)
    top10_titles, top10_scores = get_top_k_recommendations(seq_batch, k=10)

    print("=== Sample results ===")
    for i in range(len(seq_batch)):
        user_seq = seq_batch[i].numpy()
        real_next = next_batch[i].numpy().decode("utf-8")
        predicted_top1 = top1_titles[i].numpy()[0].decode("utf-8")
        predicted_top5 = [t.decode("utf-8") for t in top5_titles[i].numpy()]
        predicted_top10 = [t.decode("utf-8") for t in top10_titles[i].numpy()]

        print(f"User watched: {user_seq}")
        print(f"Real next: {real_next}")
        print(f"Predicted top-1: {predicted_top1}")
        print(f"Predicted top-5: {predicted_top5}")
        print(f"Predicted top-10: {predicted_top10}")
        print("=" * 50)
    break
