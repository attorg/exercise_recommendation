import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, Flatten, Dropout
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt
import random
import matplotlib
matplotlib.use('TkAgg')
plt.style.use('classic')


def recommend_next_movies(model, user_id, recent_movie_seq, top_k=5):
    user_arr = np.array([user_id])
    seq_arr = np.array([recent_movie_seq])
    predictions = model.predict([user_arr, seq_arr], verbose=0)[0]

    top_k_ids = predictions.argsort()[::-1][:top_k]
    top_k_scores = predictions[top_k_ids]
    return list(zip(top_k_ids, top_k_scores))



seq_length = 10
movie_embedding_dim = 64
user_embedding_dim = 640
hidden_dim = 128
batch_size = 32
num_epochs = 10
learning_rate = 0.001

ratings = pd.read_csv('../data/movielens/ratings.csv')
ratings = ratings.sort_values(['userId', 'timestamp'])

num_users = 1000
num_movies = 100

top_users = ratings['userId'].value_counts().head(num_users).index
ratings = ratings[ratings['userId'].isin(top_users)]

top_movies = ratings['movieId'].value_counts().head(num_movies).index
ratings = ratings[ratings['movieId'].isin(top_movies)]

ratings['userId'],  user_index  = pd.factorize(ratings['userId'])
ratings['movieId'], movie_index = pd.factorize(ratings['movieId'])
num_users, num_movies = len(user_index), len(movie_index)


user_groups = ratings.groupby('userId')['movieId'].apply(list)

sequences = []
for user, movie_list in user_groups.items():
    if len(movie_list) < seq_length + 1:
        continue
    for i in range(len(movie_list) - seq_length):
        seq = movie_list[i:i + seq_length]
        target = movie_list[i + seq_length]
        sequences.append((user, seq, target))

if len(sequences) == 0:
    raise ValueError("No sequence generated.")

random.shuffle(sequences)
split_idx = int(0.8 * len(sequences))
train_sequences = sequences[:split_idx]
val_sequences = sequences[split_idx:]

train_users = np.array([user for user, seq, target in train_sequences])
x_train_seq = np.array([seq for user, seq, target in train_sequences])
y_train = np.array([target for user, seq, target in train_sequences])

# import collections
# print(collections.Counter(y_train).most_common(10))

val_users = np.array([user for user, seq, target in val_sequences])
x_val_seq = np.array([seq for user, seq, target in val_sequences])
y_val = np.array([target for user, seq, target in val_sequences])

train_dataset = tf.data.Dataset.from_tensor_slices(((train_users, x_train_seq), y_train))
train_dataset = train_dataset.shuffle(10000).batch(batch_size)
val_dataset = tf.data.Dataset.from_tensor_slices(((val_users, x_val_seq), y_val)).batch(batch_size)

np.save('../saved_files/val_users.npy', val_users)
np.save('../saved_files/x_val_seq.npy', x_val_seq)
np.save('../saved_files/y_val.npy', y_val)

user_input = Input(shape=(1,), name='user_input')
movie_input = Input(shape=(seq_length,), name='movie_input')

user_embedding = Embedding(input_dim=num_users,
                           output_dim=user_embedding_dim,
                           input_length=1)(user_input)
user_embedding_flat = Flatten()(user_embedding)

movie_embedding = Embedding(input_dim=num_movies,
                            output_dim=movie_embedding_dim,
                            input_length=seq_length)(movie_input)

# lstm_out = LSTM(hidden_dim, return_sequences=True)(movie_embedding)
# lstm_out = Dropout(0.3)(lstm_out)

lstm_out = LSTM(hidden_dim)(movie_embedding)
lstm_out = Dropout(0.3)(lstm_out)

combined = Concatenate()([user_embedding_flat, lstm_out])
dense_hidden = Dense(hidden_dim, activation='relu')(combined)
dense_hidden = Dropout(0.3)(dense_hidden)

output = Dense(num_movies, activation='softmax')(dense_hidden)
# output = Dense(num_movies, activation='softmax')(combined)

model = Model(inputs=[user_input, movie_input], outputs=output)


model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer=tf.keras.optimizers.Adam(),
    metrics=[
        'accuracy',
        tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top_5_accuracy'),
        tf.keras.metrics.SparseTopKCategoricalAccuracy(k=10, name='top_10_accuracy')
    ]
)

model.summary()


history = model.fit(
    train_dataset,
    epochs=num_epochs,
    validation_data=val_dataset
)

# model.save('../saved_files/lstm_rec_sys_reduced_data.h5')
model.save('../saved_files/rec_sys_reduced_data.h5')

val_loss, top1, top5, top10 = model.evaluate(val_dataset)
print(f"Validation Loss: {val_loss:.4f}")
print(f"Top-1 Accuracy: {top1:.4f}")
print(f"Top-5 Accuracy: {top5:.4f}")
print(f"Top-10 Accuracy: {top10:.4f}")

if len(x_val_seq) > 0:
    example_user = val_users[0]
    example_seq = x_val_seq[0]
    recommended_movies = recommend_next_movies(model, example_user, example_seq, top_k=5)
    print(f"User {example_user}, last sequence: {example_seq}")
    print("Top-5 recommendations (movieId, probability):")
    for movie_id, score in recommended_movies:
        print(f"  Film {movie_id}, probability {score:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Train and Validation Loss')
plt.legend()
plt.show()