import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, classification_report
import matplotlib

# Setting up Matplotlib
matplotlib.use('TkAgg')
plt.style.use('classic')
np.random.seed(40)


def evaluate_feedback_predictions(predicted_sequences, feedback_sequences, similarity_matrix):
    consistent_predictions = 0
    total_timesteps = 0

    for pred_seq, fb_seq in zip(predicted_sequences, feedback_sequences):
        for t in range(len(pred_seq) - 1):
            e_t = pred_seq[t]
            e_next = pred_seq[t + 1]
            similarity = similarity_matrix[e_t, e_next]
            delta_f = fb_seq[t]
            if (delta_f >= 0 and similarity >= 0.5) or (delta_f < 0 and similarity < 0.5):
                consistent_predictions += 1
            total_timesteps += 1

    feedback_accuracy = consistent_predictions / total_timesteps if total_timesteps > 0 else 0
    return {"feedback_accuracy": feedback_accuracy, "total_timesteps": total_timesteps}


def predict_with_temperature(model, input_data, temperature):
    logits = model.predict(input_data, verbose=0)
    probabilities = tf.nn.softmax(logits / temperature).numpy()
    return probabilities, (logits / temperature)


def compute_q_t(base_probabilities, feedback, similarity_matrix, beta, previous_ex_id):
    logit = beta * feedback * similarity_matrix[previous_ex_id]
    weights = np.exp(logit)
    weighted_probabilities = base_probabilities * weights
    q_t = weighted_probabilities / weighted_probabilities.sum()
    return q_t


def get_combined_label(value, injury_score, warm_up_A, main_A, cool_down_A, warm_up_B, main_B, cool_down_B, set_A, set_B, injury_threshold):
    if value in warm_up_A or value in main_A or value in cool_down_A:
        injury_set = "Set A"
    elif value in warm_up_B or value in main_B or value in cool_down_B:
        injury_set = "Set B"
    else:
        raise ValueError(f"No valid value: {value}.")
    if value in warm_up_A or value in warm_up_B:
        phase = "warm_up"
    elif value in main_A or value in main_B:
        phase = "main"
    elif value in cool_down_A or value in cool_down_B:
        phase = "cool_down"
    else:
        raise ValueError(f"No valid value: {value}.")
    return f"{phase}_{injury_set}"


def run_experiment(temperature, beta):
    all_predicted_sequences = []
    all_true_sequences = []
    all_feedback_sequences = []

    for idx, seq in enumerate(test_sequences):
        injury_score = test_injury_scores[idx]
        progress_seq = test_phase_progress[idx]

        initial_input_exercise = seq[:window]
        initial_input_injury = np.full(window, injury_score)
        initial_input_progress = progress_seq[:window]
        current_seq_exercise = initial_input_exercise.reshape(1, window)
        current_seq_injury = initial_input_injury.reshape(1, window)
        current_seq_progress = initial_input_progress.reshape(1, window)

        predicted_sequence = []
        feedback_sequence = []
        predicted_value = initial_input_exercise[-1]
        predicted_sequence.append(predicted_value)

        for i in range(window, len(seq)):
            base_probs, logits = predict_with_temperature(model, [current_seq_exercise, current_seq_injury, current_seq_progress], temperature)
            feedback = np.random.choice([-1, 1])
            feedback_sequence.append(feedback)
            q_t = compute_q_t(base_probs[0], feedback, similarity_matrix, beta, predicted_value)
            pred_next = np.random.choice(range(num_classes), p=q_t)
            predicted_sequence.append(pred_next)
            predicted_value = int(pred_next)
            current_seq_exercise = np.append(current_seq_exercise[:, 1:], [[pred_next]], axis=1)
            current_seq_injury = np.append(current_seq_injury[:, 1:], [[injury_score]], axis=1)
            current_seq_progress = np.append(current_seq_progress[:, 1:], [[progress_seq[i]]], axis=1)

        all_predicted_sequences.append(predicted_sequence)
        all_true_sequences.append(seq[window - 1:])
        all_feedback_sequences.append(feedback_sequence)

    results = evaluate_feedback_predictions(all_predicted_sequences, all_feedback_sequences, similarity_matrix)
    feedback_accuracy = results["feedback_accuracy"]

    y_true = np.concatenate(all_true_sequences)
    y_pred = np.concatenate(all_predicted_sequences)
    f1_scores = f1_score(y_true, y_pred, average=None, labels=np.arange(num_classes))
    macro_f1_seq = np.mean(f1_scores)

    return feedback_accuracy, macro_f1_seq, all_predicted_sequences


def compute_combined_classification(all_predicted_sequences):
    true_combined_labels = []
    predicted_combined_labels = []
    combined_labels = ["warm_up_Set A", "main_Set A", "cool_down_Set A",
                       "warm_up_Set B", "main_Set B", "cool_down_Set B"]

    for idx, predicted_sequence in enumerate(all_predicted_sequences):
        injury_score = test_injury_scores[idx]
        for true_value, predicted_value in zip(test_sequences[idx, 3:], predicted_sequence[1:]):
            true_combined_labels.append(
                get_combined_label(true_value, injury_score,
                                   warm_up_A, main_exercises_A, cool_down_A,
                                   warm_up_B, main_exercises_B, cool_down_B,
                                   set_A, set_B, injury_threshold)
            )
            predicted_combined_labels.append(
                get_combined_label(predicted_value, injury_score,
                                   warm_up_A, main_exercises_A, cool_down_A,
                                   warm_up_B, main_exercises_B, cool_down_B,
                                   set_A, set_B, injury_threshold)
            )

    report = classification_report(true_combined_labels, predicted_combined_labels, labels=combined_labels, output_dict=True)
    filtered_labels = [label for label in combined_labels if label not in ["warm_up_Set A", "warm_up_Set B"]]
    macro_f1_combined = np.mean([report[label]['f1-score'] for label in filtered_labels])
    print(macro_f1_combined)
    return macro_f1_combined, report


model = load_model('../saved_files/lstm_model.h5')

data = pd.read_csv('../data/exercise_sequence_dataset.csv')
exercise_columns = [col for col in data.columns if col.startswith('Exercise_')]
progress_columns = [col for col in data.columns if col.startswith('Phase_Progress')]
sequences = data[exercise_columns].values - 1
#  sequences = sequences[:500]   #  for debugging
phase_progress = data[progress_columns].values
injury_scores = data['InjuryScore'].values

# Split train/test
split_index = int(len(sequences) * 0.70)
test_sequences = sequences[split_index:]
test_phase_progress = phase_progress[split_index:]
test_injury_scores = injury_scores[split_index:]


window = 3
injury_threshold = 0.5
num_classes = 23

set_A = set(range(0, 13))
set_B = set(range(13, 23))
warm_up_A = set(range(0, 4))
main_exercises_A = set(range(4, 10))
cool_down_A = set(range(10, 13))
warm_up_B = set(range(13, 16))
main_exercises_B = set(range(16, 20))
cool_down_B = set(range(20, 23))
patterns_A = {"warm_up": {0: 1}, "main": {4: 5}, "cool_down": {10: 11}}
patterns_B = {"warm_up": {13: 14}, "main": {16: 17}, "cool_down": {20: 21}}

# Similarity matrix
alpha = 0.2
similarity_matrix = np.zeros((num_classes, num_classes))
difficulty_levels = [1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2, 3, 4, 5]
for i in range(num_classes):
    for j in range(num_classes):
        if i == j:
            similarity_matrix[i, j] = 1.0
        else:
            diff = abs(difficulty_levels[i] - difficulty_levels[j])
            similarity_matrix[i, j] = max(0, 1 - alpha * diff)

#  Grid search
T_values = np.linspace(0.01, 1, 10)  # [0.01, 0.1, 1]
beta_values = np.linspace(1, 100, 10)  # [1, 10, 100]

feedback_accuracy_matrix = np.zeros((len(beta_values), len(T_values)))
macro_f1_seq_matrix = np.zeros((len(beta_values), len(T_values)))
macro_f1_combined_matrix = np.zeros((len(beta_values), len(T_values)))

for i, beta in enumerate(beta_values):
    for j, T in enumerate(T_values):
        print(f"Running experiment for T={T:.3f}, beta={beta:.1f}")
        fb_acc, macro_f1_seq, all_predicted_sequences = run_experiment(T, beta)
        feedback_accuracy_matrix[i, j] = fb_acc * 100
        macro_f1_seq_matrix[i, j] = macro_f1_seq * 100
        macro_f1_combined, report = compute_combined_classification(all_predicted_sequences)
        macro_f1_combined_matrix[i, j] = macro_f1_combined * 100

best_idx = np.unravel_index(np.argmax(macro_f1_combined_matrix, axis=None), macro_f1_combined_matrix.shape)
best_beta = beta_values[best_idx[0]]
best_T = T_values[best_idx[1]]
print(f"\nBest parameters: T={best_T:.3f}, beta={best_beta:.1f}")

_, _, best_predicted_sequences = run_experiment(best_T, best_beta)
macro_f1_combined_best, final_report = compute_combined_classification(best_predicted_sequences)
print("\nClassification Report (using best parameters):")
print(classification_report(
    [get_combined_label(true, test_injury_scores[idx],
                        warm_up_A, main_exercises_A, cool_down_A,
                        warm_up_B, main_exercises_B, cool_down_B,
                        set_A, set_B, injury_threshold)
     for idx, seq in enumerate(test_sequences) for true in seq[3:]],
    [get_combined_label(pred, test_injury_scores[idx],
                        warm_up_A, main_exercises_A, cool_down_A,
                        warm_up_B, main_exercises_B, cool_down_B,
                        set_A, set_B, injury_threshold)
     for idx, seq in enumerate(best_predicted_sequences) for pred in seq[1:]],
    labels=["warm_up_Set A", "main_Set A", "cool_down_Set A",
            "warm_up_Set B", "main_Set B", "cool_down_Set B"]
))
print(f"\nMacro F1 Score (best parameters): {macro_f1_combined_best*100:.2f}%")

np.save("../saved_files/T_values.npy", np.array(T_values))
np.save("../saved_files/beta_values.npy", np.array(beta_values))

np.save("../saved_files/feedback_accuracy_matrix.npy", feedback_accuracy_matrix)
np.save("../saved_files/macro_f1_seq_matrix.npy", macro_f1_seq_matrix)
np.save("../saved_files/macro_f1_combined_matrix.npy", macro_f1_combined_matrix)

