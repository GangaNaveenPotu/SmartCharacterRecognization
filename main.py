import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os

from src.data_loader import get_data_loaders
from src.models.hybrid_model import HybridModel
from src.train import train_one_epoch, evaluate
from src.plotting import plot_training_history, plot_confusion_matrix

def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu")
    print(f"Using device: {device}")

    # Data loaders
    train_csv_path = os.path.join(args.dataset_dir, 'emnist-balanced-train.csv')
    test_csv_path = os.path.join(args.dataset_dir, 'emnist-balanced-test.csv')
    train_loader, test_loader = get_data_loaders(train_csv_path, test_csv_path, batch_size=args.batch_size)
    
    # Model
    model = HybridModel(
        hebbian_out_channels=args.hebbian_channels,
        hebbian_patch_size=args.hebbian_patch_size,
        num_classes=47 # EMNIST Balanced has 47 classes
    ).to(device)

    # --- Unsupervised Hebbian Training ---
    if args.hebbian_epochs > 0:
        model.train_hebbian_unsupervised(train_loader, epochs=args.hebbian_epochs)
    
    # After Hebbian training, the Hebbian weights are frozen.
    # Now we train the MLP and CNN parts.
    
    # Optimizer and Loss Function
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    
    print("\n--- Starting Supervised Training ---")
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Training
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Evaluation
        val_loss, val_acc, _, _ = evaluate(model, test_loader, loss_fn, device)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    print("\n--- Supervised Training Finished ---")
    
    # --- Final Evaluation and Plotting ---
    print("\n--- Performing Final Evaluation ---")
    final_loss, final_acc, y_pred, y_true = evaluate(model, test_loader, loss_fn, device)
    print(f"Final Test Loss: {final_loss:.4f}, Final Test Acc: {final_acc:.4f}")

    # Save plots
    if args.save_plots:
        if not os.path.exists(args.plots_dir):
            os.makedirs(args.plots_dir)
        
        history_plot_path = os.path.join(args.plots_dir, 'training_history.png')
        plot_training_history(history, history_plot_path)
        
        cm_plot_path = os.path.join(args.plots_dir, 'confusion_matrix.png')
        mapping_file_path = os.path.join(args.dataset_dir, 'emnist-balanced-mapping.txt')
        plot_confusion_matrix(y_true, y_pred, mapping_file_path, cm_plot_path)

    # Save the model
    if args.save_model:
        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)
        model_path = os.path.join(args.save_dir, 'hybrid_model.pth')
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
        
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a Hybrid Hebbian-MLP-CNN model on EMNIST.")
    
    # Paths and Directories
    parser.add_argument('--dataset_dir', type=str, default='Dataset', help='Directory containing the EMNIST CSV files.')
    parser.add_argument('--save_model', action='store_true', help='Flag to save the trained model.')
    parser.add_argument('--save_dir', type=str, default='trained_models', help='Directory to save the trained model.')
    parser.add_argument('--save_plots', action='store_true', help='Flag to save the training plots.')
    parser.add_argument('--plots_dir', type=str, default='plots', help='Directory to save the training plots.')

    # Training Hyperparameters
    parser.add_argument('--epochs', type=int, default=10, help='Number of supervised training epochs.')
    parser.add_argument('--hebbian_epochs', type=int, default=1, help='Number of unsupervised Hebbian learning epochs.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training and evaluation.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for the Adam optimizer.')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to use for training (cuda or cpu).')
    
    # Model Hyperparameters
    parser.add_argument('--hebbian_channels', type=int, default=16, help='Number of output channels from the Hebbian layer.')
    parser.add_argument('--hebbian_patch_size', type=int, default=7, help='Patch size for the Hebbian filters.')

    args = parser.parse_args()
    
    main(args)
