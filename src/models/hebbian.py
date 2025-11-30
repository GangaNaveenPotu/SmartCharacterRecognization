import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.nn.modules.utils import _pair

class HebbianLayer(nn.Module):
    """
    Hebbian learning layer for unsupervised feature extraction.
    This layer learns filters from the data using Oja's rule.
    """
    def __init__(self, in_channels, out_channels, patch_size, learning_rate=0.01):
        super(HebbianLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = _pair(patch_size)
        self.learning_rate = learning_rate

        # Initialize weights randomly
        # The weights will act as convolutional filters.
        # Shape: (out_channels, in_channels, patch_height, patch_width)
        self.weights = nn.Parameter(torch.randn(out_channels, in_channels, *self.patch_size))

    def forward(self, x):
        """
        Apply the learned Hebbian filters as a convolution.
        """
        # Use the learned weights as convolutional filters
        return F.conv2d(x, self.weights, stride=1, padding='same')

    def train_unsupervised(self, data_loader, epochs=1):
        """
        Train the Hebbian filters using Oja's rule on unlabeled data.
        """
        self.train()
        print("Starting unsupervised Hebbian learning...")
        for epoch in range(epochs):
            progress_bar = tqdm(data_loader, desc=f"Hebbian Epoch {epoch+1}/{epochs}")
            for images, _ in progress_bar:
                
                # Move images to the same device as the model weights
                images = images.to(self.weights.device)

                # Extract random patches from the images
                # F.unfold extracts sliding local blocks from a batched input tensor.
                patches = F.unfold(images, kernel_size=self.patch_size, padding=0, stride=1)
                # patches shape: (batch_size, in_channels * patch_height * patch_width, num_patches)
                
                # Reshape patches for processing
                patches = patches.permute(0, 2, 1) # (batch_size, num_patches, features)
                patches = patches.reshape(-1, self.in_channels * self.patch_size[0] * self.patch_size[1])
                # patches shape: (batch_size * num_patches, features)

                # Normalize patches
                patches = F.normalize(patches, p=2, dim=1)
                
                # We need to update each filter (weight)
                for i in range(self.out_channels):
                    weight_vector = self.weights.data[i].view(1, -1) # (1, features)
                    
                    # Select a random subset of patches for this update
                    sample_indices = torch.randperm(patches.size(0))[:1024]
                    sampled_patches = patches[sample_indices] # (1024, features)

                    # Calculate neuron output y = W^T * x
                    # Here, x is the batch of patches
                    y = torch.matmul(sampled_patches, weight_vector.t()) # (1024, 1)

                    # Oja's rule: ΔW = η * (y*x - y^2*W)
                    # We compute the average update over the batch of patches
                    
                    # Term 1: y * x
                    yx = torch.matmul(y.t(), sampled_patches) # (1, features)
                    
                    # Term 2: y^2 * W
                    y_squared_w = torch.sum(y**2) * weight_vector # (1, features)
                    
                    # Average delta
                    delta_w = self.learning_rate * (yx - y_squared_w) / len(sampled_patches)
                    
                    # Update the weight
                    self.weights.data[i] += delta_w.view(self.in_channels, *self.patch_size)

            print(f"Hebbian Epoch {epoch+1} completed.")
        
        print("Unsupervised Hebbian learning finished.")
        # After training, we want to use the weights for inference, so we freeze them.
        self.weights.requires_grad = False


if __name__ == '__main__':
    # Example of how to use the HebbianLayer
    
    # 1. Dummy data loader
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples=1000):
            self.num_samples = num_samples
        def __len__(self):
            return self.num_samples
        def __getitem__(self, idx):
            # Return a random 1x28x28 image and a dummy label
            return torch.randn(1, 28, 28), 0

    dummy_loader = torch.utils.data.DataLoader(DummyDataset(), batch_size=32)
    
    # 2. Initialize Hebbian Layer
    hebbian_layer = HebbianLayer(in_channels=1, out_channels=16, patch_size=7, learning_rate=0.01)
    
    # 3. Perform unsupervised training
    hebbian_layer.train_unsupervised(dummy_loader, epochs=1)
    
    # 4. Check the learned weights (filters)
    print("Shape of learned weights:", hebbian_layer.weights.shape)
    
    # 5. Test the forward pass
    hebbian_layer.eval()
    test_images, _ = next(iter(dummy_loader))
    feature_maps = hebbian_layer(test_images)
    print("Shape of output feature maps:", feature_maps.shape)

    # Optional: Visualize the learned filters
    import matplotlib.pyplot as plt

    filters = hebbian_layer.weights.data.cpu()
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        if i < hebbian_layer.out_channels:
            ax.imshow(filters[i, 0], cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
    plt.suptitle("Learned Hebbian Filters")
    plt.show()

