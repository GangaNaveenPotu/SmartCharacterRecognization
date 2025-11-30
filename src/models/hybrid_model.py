import torch
import torch.nn as nn
from .hebbian import HebbianLayer
from .mlp import MLP
from .cnn import CNN

class HybridModel(nn.Module):
    """
    The full hybrid model that integrates the Hebbian layer, MLP, and CNN.
    """
    def __init__(self, hebbian_out_channels, hebbian_patch_size, num_classes=47):
        """
        Args:
            hebbian_out_channels (int): Number of filters for the Hebbian layer.
            hebbian_patch_size (int): Patch size for the Hebbian layer filters.
            num_classes (int): The number of output classes.
        """
        super(HybridModel, self).__init__()

        # 1. Hebbian Layer for unsupervised feature extraction
        self.hebbian_layer = HebbianLayer(
            in_channels=1,
            out_channels=hebbian_out_channels,
            patch_size=hebbian_patch_size
        )

        # 2. MLP for coarse classification
        # Input size for MLP is the output of the Hebbian layer
        mlp_input_size = hebbian_out_channels * 28 * 28
        self.mlp = MLP(input_size=mlp_input_size, num_classes=num_classes)

        # 3. CNN for refined prediction
        self.cnn = CNN(num_classes=num_classes)

    def forward(self, x):
        """
        Defines the data flow through the hybrid model.
        Args:
            x (torch.Tensor): The input image tensor.
                              Shape: (batch_size, 1, 28, 28)
        """
        # Step 1: Hebbian unsupervised feature extraction
        hebbian_features = self.hebbian_layer(x)

        # Step 2: MLP coarse classification
        mlp_output = self.mlp(hebbian_features)

        # Step 3: CNN refined prediction
        # The CNN takes the original image and the MLP's output
        cnn_output = self.cnn(x, mlp_output)
        
        # Return both outputs. This can be useful for a combined loss function.
        return mlp_output, cnn_output

    def train_hebbian_unsupervised(self, data_loader, epochs=1):
        """
        A convenience method to trigger the unsupervised training of the
        internal Hebbian layer.
        """
        self.hebbian_layer.train_unsupervised(data_loader, epochs)


if __name__ == '__main__':
    # Example of how to use the HybridModel
    
    # Parameters
    batch_size = 32
    num_classes = 47
    hebbian_channels = 16
    hebbian_patch = 7
    
    # 1. Create a dummy input image tensor
    dummy_image = torch.randn(batch_size, 1, 28, 28)
    
    # 2. Initialize the full HybridModel
    hybrid_model = HybridModel(
        hebbian_out_channels=hebbian_channels,
        hebbian_patch_size=hebbian_patch,
        num_classes=num_classes
    )
    
    # Note: In a real scenario, you would first train the Hebbian layer
    # print("Simulating unsupervised Hebbian training...")
    # class DummyDataset(torch.utils.data.Dataset):
    #     def __len__(self): return 100
    #     def __getitem__(self, idx): return torch.randn(1, 28, 28), 0
    # dummy_loader = torch.utils.data.DataLoader(DummyDataset(), batch_size=batch_size)
    # hybrid_model.train_hebbian_unsupervised(dummy_loader, epochs=1)
    # print("Hebbian training simulation finished.")
    
    # 3. Perform a forward pass
    hybrid_model.eval()
    mlp_out, cnn_out = hybrid_model(dummy_image)
    
    # 4. Check the output shapes
    print("Hybrid model initialized successfully.")
    print("Input image shape:", dummy_image.shape)
    print("MLP output shape:", mlp_out.shape)
    print("CNN output shape:", cnn_out.shape)
    
    assert mlp_out.shape == (batch_size, num_classes), "MLP output shape is incorrect!"
    assert cnn_out.shape == (batch_size, num_classes), "CNN output shape is incorrect!"
    
    print("Forward pass test successful.")
