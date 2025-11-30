import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron (MLP) for coarse classification.
    This model takes the flattened feature maps from the Hebbian layer as input.
    """
    def __init__(self, input_size, num_classes=47):
        """
        Args:
            input_size (int): The number of input features after flattening the
                              Hebbian layer's output. (e.g., 16 * 28 * 28)
            num_classes (int): The number of output classes.
        """
        super(MLP, self).__init__()
        self.input_size = input_size
        self.num_classes = num_classes

        self.network = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        """
        Forward pass for the MLP.
        Args:
            x (torch.Tensor): The input tensor from the Hebbian layer, with
                              shape (batch_size, channels, height, width).
        """
        # Flatten the input tensor
        x = x.view(x.size(0), -1)
        
        # Check if the flattened size matches the expected input_size
        if x.size(1) != self.input_size:
            raise ValueError(f"Input tensor has wrong size. Expected {self.input_size}, got {x.size(1)}")
            
        return self.network(x)

if __name__ == '__main__':
    # Example of how to use the MLP model
    
    # Parameters
    batch_size = 32
    in_channels = 16 # from Hebbian layer
    height = 28
    width = 28
    num_classes = 47 # EMNIST Balanced
    
    input_size = in_channels * height * width
    
    # 1. Create a dummy input tensor (simulating output from HebbianLayer)
    dummy_input = torch.randn(batch_size, in_channels, height, width)
    
    # 2. Initialize MLP model
    mlp_model = MLP(input_size=input_size, num_classes=num_classes)
    
    # 3. Perform a forward pass
    output = mlp_model(dummy_input)
    
    # 4. Check the output shape
    print("MLP model initialized successfully.")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    
    assert output.shape == (batch_size, num_classes), "Output shape is incorrect!"
    
    print("Forward pass test successful.")
