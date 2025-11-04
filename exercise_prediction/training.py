import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.layers import Dense, Dropout, LSTM, Embedding, Input, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from sklearn.model_selection import train_test_split

tf.random.set_seed(40)

# Load data
data = pd.read_csv('../data/exercise_sequence_dataset.csv')

# Extract exercise sequences, injury scores, and phase progress
exercise_columns = [col for col in data.columns if col.startswith('Exercise_')]
progress_columns = [col for col in data.columns if col.startswith('Phase_Progress')]

sequences = data[exercise_columns].values - 1  # Convert to 0-based indexing
injury_scores = data['InjuryScore'].values
phase_progress = data[progress_columns].values

# Parameters
window = 3  # Length of each input sequence window
num_exercises = 23  # Total number of exercise classes

# Prepare the dataset with sequences, injury scores, and phase progress
X_exercise = []
X_injury = []
X_progress = []
y = []

for idx, seq in enumerate(sequences):
    injury_score = injury_scores[idx]  # Injury score for the current sequence
    progress_seq = phase_progress[idx]  # Phase progress for the current sequence
    for i in range(len(seq) - window):
        # Create the windowed input with exercise IDs, injury score, and phase progress
        exercise_window = seq[i:i + window]  # Shape (window,)
        injury_window = np.full(window, injury_score)  # Shape (window,)
        progress_window = progress_seq[i:i + window]  # Shape (window,)

        X_exercise.append(exercise_window)
        X_injury.append(injury_window)
        X_progress.append(progress_window)
        y.append(seq[i + window])  # Target is the next exercise after the window

# Convert to numpy arrays
X_exercise = np.array(X_exercise)  # Shape (num_samples, window)
X_injury = np.array(X_injury)  # Shape (num_samples, window)
X_progress = np.array(X_progress)  # Shape (num_samples, window)
y = np.array(y)  # Shape (num_samples,)

split_idx = int(0.7 * len(X_exercise))  # 70% for training, 30% for testing

# Sequential split
x_train_exercise = X_exercise[:split_idx]
x_test_exercise = X_exercise[split_idx:]
x_train_injury = X_injury[:split_idx]
x_test_injury = X_injury[split_idx:]
x_train_progress = X_progress[:split_idx]
x_test_progress = X_progress[split_idx:]
y_train = y[:split_idx]
y_test = y[split_idx:]

# Model building
# Input for exercise IDs
input_exercise = Input(shape=(window,), name='exercise_input')
# embedding = Embedding(input_dim=num_exercises, output_dim=8, input_length=window)(input_exercise)
embedding = Embedding(input_dim=num_exercises, output_dim=1, input_length=window)(input_exercise)

# Input for injury scores
input_injury = Input(shape=(window,), name='injury_input')
injury_reshaped = tf.expand_dims(input_injury, axis=-1)  # Shape (None, window, 1)

# Input for phase progress
input_progress = Input(shape=(window,), name='progress_input')
progress_reshaped = tf.expand_dims(input_progress, axis=-1)  # Shape (None, window, 1)

# Concatenate all inputs
combined = Concatenate(axis=-1)([embedding, injury_reshaped, progress_reshaped])

# LSTM layer
lstm_out = LSTM(units=120)(combined)
dropout = Dropout(0.3)(lstm_out)
output = Dense(units=num_exercises, activation='softmax')(dropout)  # 23 output classes

# Define the model with three inputs and one output
model = Model(inputs=[input_exercise, input_injury, input_progress], outputs=output)

# Compile the model
model.compile(optimizer='adam', loss=SparseCategoricalCrossentropy(), metrics=['accuracy'])

# Train the model
history = model.fit(
    [x_train_exercise, x_train_injury, x_train_progress], y_train,
    validation_data=([x_test_exercise, x_test_injury, x_test_progress], y_test),
    epochs=25
)

# Save the model
model.save('../saved_files/lstm_model.h5')

# Save the training history
with open('../saved_files/training_history.pkl', 'wb') as file_pi:
    pickle.dump(history.history, file_pi)
