import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    """
    A Convolutional Neural Network (CNN) for refined prediction.
    This model takes the original image and the MLP's coarse probability
    distribution as input.
    """
    def __init__(self, num_classes=47):
        """
        Args:
            num_classes (int): The number of output classes. The number of
                               input channels will be 1 (original image) +
                               num_classes (MLP probabilities).
        """
        super(CNN, self).__init__()
        self.num_classes = num_classes
        self.input_channels = 1 + num_classes

        # Convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # The input size to the fully connected layer will be 64 * 7 * 7
        # because the 28x28 image is downsampled twice by MaxPool2d (28/2 -> 14/2 -> 7)
        self.fc_input_size = 64 * 7 * 7

        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(self.fc_input_size, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, image, mlp_output):
        """
        Forward pass for the CNN.
        Args:
            image (torch.Tensor): The original input image.
                                  Shape: (batch_size, 1, 28, 28)
            mlp_output (torch.Tensor): The output logits from the MLP.
                                       Shape: (batch_size, num_classes)
        """
        # Convert MLP output logits to probabilities
        mlp_probs = F.softmax(mlp_output, dim=1)
        
        # Expand probabilities to match the image's spatial dimensions
        # mlp_probs shape: (batch_size, num_classes) -> (batch_size, num_classes, 1, 1)
        mlp_probs_expanded = mlp_probs.view(-1, self.num_classes, 1, 1)
        # -> (batch_size, num_classes, 28, 28)
        mlp_probs_expanded = mlp_probs_expanded.expand(-1, -1, image.size(2), image.size(3))

        # Concatenate the original image with the MLP probabilities along the channel dimension
        combined_input = torch.cat([image, mlp_probs_expanded], dim=1)
        
        if combined_input.size(1) != self.input_channels:
            raise ValueError(f"Input tensor has wrong channel dimension. Expected {self.input_channels}, got {combined_input.size(1)}")

        # Pass through convolutional layers
        x = self.conv_layers(combined_input)
        
        # Flatten the output for the fully connected layers
        x = x.view(x.size(0), -1)
        
        # Pass through fully connected layers
        x = self.fc_layers(x)
        
        return x

if __name__ == '__main__':
    # Example of how to use the CNN model
    
    # Parameters
    batch_size = 32
    num_classes = 47 # EMNIST Balanced
    
    # 1. Create dummy input tensors
    dummy_image = torch.randn(batch_size, 1, 28, 28)
    dummy_mlp_output = torch.randn(batch_size, num_classes) # Logits from MLP
    
    # 2. Initialize CNN model
    cnn_model = CNN(num_classes=num_classes)
    
    # 3. Perform a forward pass
    output = cnn_model(dummy_image, dummy_mlp_output)
    
    # 4. Check the output shape
    print("CNN model initialized successfully.")
    print("Image input shape:", dummy_image.shape)
    print("MLP output input shape:", dummy_mlp_output.shape)
    print("Final output shape:", output.shape)
    
    assert output.shape == (batch_size, num_classes), "Output shape is incorrect!"
    
    print("Forward pass test successful.")
