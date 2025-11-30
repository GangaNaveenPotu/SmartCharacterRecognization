import torch
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np

from src.models.hybrid_model import HybridModel
from src.data_loader import EMNISTDataset
from src.plotting import load_class_mapping

def predict(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == 'cuda' else "cpu")
    print(f"Using device: {device}")

    # Load class mapping
    mapping_file_path = os.path.join(args.dataset_dir, 'emnist-balanced-mapping.txt')
    class_mapping = load_class_mapping(mapping_file_path)

    # Load the model
    model = HybridModel(
        hebbian_out_channels=args.hebbian_channels,
        hebbian_patch_size=args.hebbian_patch_size,
        num_classes=47
    ).to(device)
    
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    # Load the dataset
    test_csv_path = os.path.join(args.dataset_dir, 'emnist-balanced-test.csv')
    # We load the dataset without the normalization transform to view the original image
    test_dataset = EMNISTDataset(csv_file=test_csv_path, transform=None)
    
    if args.image_index >= len(test_dataset):
        print(f"Error: Image index {args.image_index} is out of bounds. The test dataset has {len(test_dataset)} images.")
        return

    # Get the specific image and label
    image_raw, label = test_dataset[args.image_index]
    
    # Preprocess the image for the model (apply normalization)
    # The same normalization as used in training
    image_transformed = image_raw.float() / 255.0
    image_transformed = (image_transformed - 0.5) / 0.5
    image_transformed = image_transformed.to(device).unsqueeze(0) # Add batch dimension

    # Perform prediction
    with torch.no_grad():
        _, cnn_output = model(image_transformed)
        _, predicted_idx = torch.max(cnn_output, 1)
    
    predicted_idx = predicted_idx.item()
    true_label_idx = label.item()

    # Get character labels
    predicted_char = class_mapping.get(predicted_idx, "Unknown")
    true_char = class_mapping.get(true_label_idx, "Unknown")

    # Display the results
    print(f"\n--- Prediction for image index: {args.image_index} ---")
    print(f"True Label:     {true_char} (Class {true_label_idx})")
    print(f"Predicted Label: {predicted_char} (Class {predicted_idx})")
    print(f"Correct:        {'Yes' if predicted_idx == true_label_idx else 'No'}")
    
    # Show the image
    plt.imshow(image_raw.squeeze(), cmap='gray')
    plt.title(f"True: {true_char} | Predicted: {predicted_char}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test the trained Hybrid Model on a single EMNIST image.")

    # Paths and Directories
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model (.pth file).')
    parser.add_argument('--dataset_dir', type=str, default='Dataset', help='Directory containing the EMNIST CSV files.')

    # Prediction arguments
    parser.add_argument('--image_index', type=int, default=100, help='Index of the image in the test set to predict.')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to use for prediction.')

    # Model Hyperparameters (must match the trained model)
    parser.add_argument('--hebbian_channels', type=int, default=16, help='Number of output channels from the Hebbian layer.')
    parser.add_argument('--hebbian_patch_size', type=int, default=7, help='Patch size for the Hebbian filters.')

    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
    else:
        predict(args)
