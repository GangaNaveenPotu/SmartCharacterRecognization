import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix

def load_class_mapping(mapping_file_path):
    """
    Loads the EMNIST class mapping from the provided txt file.
    The file format is expected to be: <class_id> <ascii_code>
    """
    mapping = {}
    with open(mapping_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                class_id, ascii_code = int(parts[0]), int(parts[1])
                mapping[class_id] = chr(ascii_code)
    return mapping

def plot_training_history(history, save_path):
    """
    Plots the training and validation loss and accuracy. 
    
    Args:
        history (dict): A dictionary containing 'train_loss', 'train_acc',
                        'val_loss', and 'val_acc' lists.
        save_path (str): Path to save the plot image.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plotting Loss
    ax1.plot(epochs, history['train_loss'], 'bo-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plotting Accuracy
    ax2.plot(epochs, history['train_acc'], 'bo-', label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], 'ro-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training history plot saved to {save_path}")

def plot_confusion_matrix(y_true, y_pred, mapping_file_path, save_path):
    """
    Computes and plots the confusion matrix.
    
    Args:
        y_true (np.array): Ground truth labels.
        y_pred (np.array): Predicted labels.
        mapping_file_path (str): Path to the EMNIST mapping file.
        save_path (str): Path to save the plot image.
    """
    class_mapping = load_class_mapping(mapping_file_path)
    class_labels = [class_mapping.get(i, str(i)) for i in range(len(class_mapping))]

    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(20, 20))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels)
    
    plt.title('Confusion Matrix', fontsize=20)
    plt.ylabel('Actual Label', fontsize=15)
    plt.xlabel('Predicted Label', fontsize=15)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix plot saved to {save_path}")

if __name__ == '__main__':
    # Example usage
    # Create dummy history and data
    history = {
        'train_loss': [0.5, 0.4, 0.3, 0.2, 0.1],
        'train_acc': [0.8, 0.85, 0.9, 0.92, 0.95],
        'val_loss': [0.6, 0.5, 0.4, 0.3, 0.2],
        'val_acc': [0.75, 0.8, 0.82, 0.88, 0.91]
    }
    
    # Create dummy mapping file for testing
    dummy_mapping_path = 'dummy_mapping.txt'
    with open(dummy_mapping_path, 'w') as f:
        for i in range(10):
            f.write(f"{i} {ord(str(i))}\n") # 0-9
    
    y_true = np.random.randint(0, 10, 100)
    y_pred = y_true.copy()
    # Introduce some errors
    for i in range(15):
        y_pred[np.random.randint(0, 100)] = np.random.randint(0, 10)

    # Define save directory
    output_dir = 'test_plots'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Test plotting functions
    plot_training_history(history, os.path.join(output_dir, 'history.png'))
    plot_confusion_matrix(y_true, y_pred, dummy_mapping_path, os.path.join(output_dir, 'confusion_matrix.png'))
    
    print("Plotting functions tested successfully.")
    os.remove(dummy_mapping_path)
