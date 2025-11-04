import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# Setting up Matplotlib
matplotlib.use('TkAgg')
plt.style.use('classic')

# Load saved data
T_values = np.load("../saved_files/T_values.npy")
beta_values = np.load("../saved_files/beta_values.npy")
macro_f1_combined_matrix = np.load("../saved_files/macro_f1_combined_matrix.npy")
feedback_accuracy_matrix = np.load("../saved_files/feedback_accuracy_matrix.npy")

# Select indices to show fewer labels
T_indices = np.linspace(0, len(T_values) - 1, num=3, dtype=int)
beta_indices = np.linspace(0, len(beta_values) - 1, num=3, dtype=int)

# Define custom tick labels for x and y axes
custom_T_labels = [r"$0.01$", r"$0.45$", r"$1$"]
custom_beta_labels = [r"$1$", r"$45$", r"$100$"]

# Define custom tick labels for the colorbars
custom_cbar_labels1 = [r"$0$", r"$60$", r"$100$"]
custom_cbar_labels2 = [r"$0$", r"$80$", r"$100$"]

# ============================
# Figure 1: Macro F1 Score Combined
# ============================
fig1, ax1 = plt.subplots(figsize=(7, 6))

im1 = ax1.imshow(macro_f1_combined_matrix, cmap="viridis", interpolation='gaussian')
ax1.set_xlabel(r"$T$", fontsize=20)
ax1.set_ylabel(r"$\beta$", fontsize=20)
ax1.set_xticks(T_indices)
ax1.set_yticks(beta_indices)
ax1.set_xticklabels(custom_T_labels, fontsize=15)
ax1.set_yticklabels(custom_beta_labels, fontsize=15)
ax1.invert_yaxis()  # Invert y-axis so that the smallest values are at the bottom

cbar1 = fig1.colorbar(im1, ax=ax1)
cbar1.set_label(r"$\%$", rotation=360, fontsize=15)
cbar1.set_ticks([np.min(macro_f1_combined_matrix), 60, np.max(macro_f1_combined_matrix)])
cbar1.set_ticklabels(custom_cbar_labels1)
cbar1.ax.tick_params(labelsize=18)

plt.tight_layout()
plt.savefig("../figure/macro_f1_heatmap.pdf", format="pdf", bbox_inches="tight")

# ============================
# Figure 2: Feedback Accuracy
# ============================
fig2, ax2 = plt.subplots(figsize=(7, 6))

im2 = ax2.imshow(feedback_accuracy_matrix, cmap="viridis", interpolation='gaussian')
ax2.set_xlabel(r"$T$", fontsize=20)
ax2.set_ylabel(r"$\beta$", fontsize=20)
ax2.set_xticks(T_indices)
ax2.set_yticks(beta_indices)
ax2.set_xticklabels(custom_T_labels, fontsize=15)
ax2.set_yticklabels(custom_beta_labels, fontsize=15)
ax2.invert_yaxis()  # Invert y-axis so that the smallest values are at the bottom

cbar2 = fig2.colorbar(im2, ax=ax2)
cbar2.set_label(r"$\%$", rotation=360, fontsize=15)
cbar2.set_ticks([np.min(feedback_accuracy_matrix), 80, np.max(feedback_accuracy_matrix)])
cbar2.set_ticklabels(custom_cbar_labels2)
cbar2.ax.tick_params(labelsize=18)

plt.tight_layout()
plt.savefig("../figure/feedback_accuracy_heatmap.pdf", format="pdf", bbox_inches="tight")
plt.show()
