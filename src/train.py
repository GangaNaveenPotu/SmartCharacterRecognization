import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np

def train_one_epoch(model, data_loader, optimizer, loss_fn, device):
    """
    Handles the training logic for a single epoch.
    """
    model.train()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(data_loader, desc="Training", leave=False)
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        mlp_output, cnn_output = model(images)

        # Combined loss
        loss_mlp = loss_fn(mlp_output, labels)
        loss_cnn = loss_fn(cnn_output, labels)
        loss = loss_mlp + loss_cnn  # Simple sum, could be weighted

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Update metrics
        total_loss += loss.item()
        
        # Accuracy is based on the final CNN output
        _, predicted = torch.max(cnn_output, 1)
        correct_predictions += (predicted == labels).sum().item()
        total_samples += labels.size(0)

        progress_bar.set_postfix(loss=total_loss / total_samples, acc=correct_predictions / total_samples)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy


def evaluate(model, data_loader, loss_fn, device):
    """
    Evaluates the model's performance on the evaluation set.
    """
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    all_preds = []
    all_labels = []

    progress_bar = tqdm(data_loader, desc="Evaluating", leave=False)
    with torch.no_grad():
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            mlp_output, cnn_output = model(images)

            # Combined loss
            loss_mlp = loss_fn(mlp_output, labels)
            loss_cnn = loss_fn(cnn_output, labels)
            loss = loss_mlp + loss_cnn

            # Update metrics
            total_loss += loss.item()
            
            # Accuracy is based on the final CNN output
            _, predicted = torch.max(cnn_output, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            progress_bar.set_postfix(loss=total_loss / total_samples, acc=correct_predictions / total_samples)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)
