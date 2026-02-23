import matplotlib.pyplot as plt

def combine_histories(h1, h2):
    history = {}
    for key in h1.history.keys():
        history[key] = h1.history[key] + h2.history[key]
    return history

history = combine_histories(history_feature, history_fine)

epochs = range(1, len(history["loss"]) + 1)

plt.figure(figsize=(8,5))
plt.plot(epochs, history["accuracy"], label="Train Accuracy")
plt.plot(epochs, history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(epochs, history["loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"], label="Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(epochs, history["precision"], label="Train Precision")
plt.plot(epochs, history["val_precision"], label="Val Precision")
plt.xlabel("Epochs")
plt.ylabel("Precision")
plt.legend()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(epochs, history["recall"], label="Train Recall")
plt.plot(epochs, history["val_recall"], label="Val Recall")
plt.xlabel("Epochs")
plt.ylabel("Recall")
plt.legend()
plt.show()