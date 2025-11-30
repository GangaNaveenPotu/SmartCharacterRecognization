import torch
import argparse
import os
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import numpy as np

from src.models.hybrid_model import HybridModel
from src.plotting import load_class_mapping
from torchvision.transforms import v2

def process_image(image_path):
    """
    Loads a custom image, processes it to match the EMNIST format,
    and prepares it for the model.

    Args:
        image_path (str): Path to the custom image file.

    Returns:
        A tuple of (original_image, processed_tensor)
    """
    # 1. Load Image and Convert to Grayscale
    img = Image.open(image_path).convert('L')
    
    # 2. Invert Colors
    # EMNIST is white characters on black background. User images are often black on white.
    img = ImageOps.invert(img)

    # 3. Resize to 28x28
    img = img.resize((28, 28), Image.BICUBIC)
    
    # 4. Convert to Tensor and Normalize
    # Define the same transformations used during training
    transform = v2.Compose([
        v2.ToImage(), # Converts PIL to tensor
        v2.ToDtype(torch.float32, scale=True), # Converts to float and scales to [0, 1]
        v2.Normalize((0.5,), (0.5,)),      # Normalize to [-1, 1]
    ])
    
    processed_tensor = transform(img)
    
    return img, processed_tensor

def predict_custom(args):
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

    # Process the custom image
    try:
        original_image, image_tensor = process_image(args.image_path)
    except FileNotFoundError:
        print(f"Error: Image file not found at '{args.image_path}'")
        print("Please update the path to your custom image.")
        return
        
    image_tensor = image_tensor.to(device).unsqueeze(0) # Add batch dimension

    # Perform prediction
    with torch.no_grad():
        _, cnn_output = model(image_tensor)
        _, predicted_idx = torch.max(cnn_output, 1)
    
    predicted_idx = predicted_idx.item()
    predicted_char = class_mapping.get(predicted_idx, "Unknown")

    # Display the results
    print(f"\n--- Prediction for custom image: {args.image_path} ---")
    print(f"Predicted Label: {predicted_char} (Class {predicted_idx})")
    
    # Show the preprocessed image that the model sees
    plt.imshow(original_image, cmap='gray')
    plt.title(f"Predicted: {predicted_char}")
    plt.show()

if __name__ == '__main__':
    # --- IMPORTANT ---
    # To test your own image, you can either pass the path as a command-line argument
    # or you can replace the placeholder path directly in this script.
    
    # === OPTION 1: Replace the path here (as requested) ===
    # Example: custom_image_path = "path/to/your/image.png"
    custom_image_path_placeholder = "Testing/letter.png" 

    parser = argparse.ArgumentParser(description="Test the trained Hybrid Model on a custom image.")

    # Paths
    parser.add_argument('--model_path', type=str, default='trained_models/hybrid_model.pth', help='Path to the trained model (.pth file).')
    parser.add_argument('--image_path', type=str, default=custom_image_path_placeholder, help='Path to the custom image file.')
    parser.add_argument('--dataset_dir', type=str, default='Dataset', help='Directory containing the EMNIST mapping file.')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cpu', choices=['cuda', 'cpu'], help='Device to use for prediction.')

    # Model Hyperparameters (must match the trained model)
    parser.add_argument('--hebbian_channels', type=int, default=16, help='Number of output channels from the Hebbian layer.')
    parser.add_argument('--hebbian_patch_size', type=int, default=7, help='Patch size for the Hebbian filters.')

    args = parser.parse_args()
    
    predict_custom(args)
