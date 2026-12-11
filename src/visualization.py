"""Matplotlib and Seaborn chart helpers styled for the dark obsidian-teal UI."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import CLASSES

BG = "#0a1115"
CARD = "#101b20"
TEXT = "#edf7f5"
MUTED = "#9aadaa"
TEAL = "#24e6c3"
SKY = "#38bdf8"
AMBER = "#f5ca79"
GRID = "#1c2d32"


def _style_ax(ax):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.6)


def plot_waveform(raw, processed, sr):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.0), facecolor=BG, sharex=False)
    t_raw = np.arange(len(raw)) / sr
    t_proc = np.arange(len(processed)) / sr

    axes[0].plot(t_raw, raw, color=MUTED, linewidth=0.7)
    axes[0].set_title("Raw Audio Waveform (Mono 22.05 kHz)", color=TEXT, fontsize=10, pad=6)
    axes[0].set_ylabel("Amp", color=MUTED, fontsize=8.5)
    _style_ax(axes[0])

    axes[1].plot(t_proc, processed, color=TEAL, linewidth=0.75)
    axes[1].set_title("Noise-Reduced & Peak-Normalised Waveform", color=TEXT, fontsize=10, pad=6)
    axes[1].set_xlabel("Time (s)", color=MUTED, fontsize=8.5)
    axes[1].set_ylabel("Amp", color=MUTED, fontsize=8.5)
    _style_ax(axes[1])

    fig.tight_layout()
    return fig


def plot_features(feature_matrix, sr):
    """Plot MFCC (0..19) heatmap and Chroma (20..31) profile."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), facecolor=BG)
    mfcc = feature_matrix[:, :20].T
    chroma = feature_matrix[:, 20:32].T

    sns.heatmap(mfcc, ax=axes[0], cmap="mako", cbar=True)
    axes[0].set_title("MFCC Timbre Coefficients (1–20)", color=TEXT, fontsize=10, pad=6)
    axes[0].set_ylabel("MFCC #", color=MUTED, fontsize=8.5)
    axes[0].tick_params(colors=MUTED, labelsize=8)

    sns.heatmap(chroma, ax=axes[1], cmap="crest", cbar=True,
                yticklabels=["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])
    axes[1].set_title("12-Bin Chroma Pitch Energy", color=TEXT, fontsize=10, pad=6)
    axes[1].set_xlabel("Frame Index", color=MUTED, fontsize=8.5)
    axes[1].tick_params(colors=MUTED, labelsize=8)

    fig.tight_layout()
    return fig


def plot_probabilities(probabilities):
    """Compare KNN, RNN and Final averaged class probabilities."""
    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=BG)
    _style_ax(ax)
    x = np.arange(len(CLASSES))
    series = [(name, probs) for name, probs in probabilities.items() if probs]
    width = 0.72 / max(1, len(series))
    palette = {"KNN": TEAL, "RNN": SKY, "Final": AMBER}

    for idx, (name, probs) in enumerate(series):
        vals = [probs.get(c, 0.0) * 100.0 for c in CLASSES]
        offset = (idx - (len(series) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=name, color=palette.get(name, TEAL), alpha=0.92)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, color=TEXT, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Probability (%)", color=MUTED, fontsize=9)
    ax.set_title("Instrument Probability Comparison (KNN vs RNN vs Final)", color=TEXT, fontsize=10.5, pad=8)
    legend = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)
    legend.get_frame().set_alpha(0.9)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(5.6, 4.4), facecolor=BG)
    arr = np.asarray(cm)
    sns.heatmap(arr, annot=True, fmt="d", cmap="YlGnBu", xticklabels=CLASSES,
                yticklabels=CLASSES, ax=ax, cbar=False)
    ax.set_title(title, color=TEXT, fontsize=10.5, pad=8)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=9)
    ax.set_ylabel("Actual", color=MUTED, fontsize=9)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    fig.tight_layout()
    return fig


def plot_metric_comparison(chart):
    """Grouped bar chart of Accuracy, Precision, Recall, F1-score for KNN vs RNN."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8), facecolor=BG)
    _style_ax(ax)
    metrics_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(metrics_names))
    models = list(chart.keys())
    width = 0.34 if len(models) > 1 else 0.48
    colors = {"KNN": TEAL, "RNN": SKY}

    for i, model_name in enumerate(models):
        vals = [chart[model_name][m] * 100.0 for m in metrics_names]
        offset = (i - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=model_name, color=colors.get(model_name, TEAL))

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, color=TEXT, fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)", color=MUTED, fontsize=9)
    ax.set_title("Model Performance Comparison", color=TEXT, fontsize=10.5, pad=8)
    ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_training_history(history):
    """Plot RNN training vs validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), facecolor=BG)
    epochs = np.arange(1, len(history.get("loss", [])) + 1)

    _style_ax(axes[0])
    axes[0].plot(epochs, history.get("accuracy", []), color=TEAL, label="Train")
    if "val_accuracy" in history:
        axes[0].plot(epochs, history["val_accuracy"], color=SKY, label="Validation")
    axes[0].set_title("RNN Accuracy per Epoch", color=TEXT, fontsize=10)
    axes[0].set_xlabel("Epoch", color=MUTED, fontsize=8.5)
    axes[0].legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    _style_ax(axes[1])
    axes[1].plot(epochs, history.get("loss", []), color=TEAL, label="Train")
    if "val_loss" in history:
        axes[1].plot(epochs, history["val_loss"], color=AMBER, label="Validation")
    axes[1].set_title("RNN Loss per Epoch", color=TEXT, fontsize=10)
    axes[1].set_xlabel("Epoch", color=MUTED, fontsize=8.5)
    axes[1].legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    fig.tight_layout()
    return fig
