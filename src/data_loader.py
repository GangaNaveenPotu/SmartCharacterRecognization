import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2

class EMNISTDataset(Dataset):
    """
    Custom PyTorch Dataset for the EMNIST dataset from CSV files.
    """
    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_frame = pd.read_csv(csv_file, header=None)
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # The first column is the label
        label = self.data_frame.iloc[idx, 0]
        # The rest of the columns are the image pixels
        image = self.data_frame.iloc[idx, 1:].values.astype('uint8')
        image = image.reshape(28, 28)

        # The EMNIST dataset images are flipped and rotated. We need to un-flip and un-rotate them.
        image = np.fliplr(image)
        image = np.rot90(image)
        
        # Convert to tensor, keeping it as uint8
        image = torch.from_numpy(image.copy()).unsqueeze(0) # Add channel dimension
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_data_loaders(train_csv_path, test_csv_path, batch_size=64):
    """
    Returns data loaders for the EMNIST training and test sets.
    """
    
    transform = v2.Compose([
        v2.ToDtype(torch.float32, scale=True), # Convert to float and scale to [0, 1]
        v2.Normalize((0.5,), (0.5,)),      # Normalize to [-1, 1]
    ])

    train_dataset = EMNISTDataset(csv_file=train_csv_path, transform=transform)
    test_dataset = EMNISTDataset(csv_file=test_csv_path, transform=transform)

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

if __name__ == '__main__':
    # Example of how to use the data loader
    train_csv = r'D:\New folder\Dataset/emnist-balanced-train.csv'
    test_csv = r'D:\New folder\Dataset/emnist-balanced-test.csv'

    train_loader, test_loader = get_data_loaders(train_csv, test_csv, batch_size=32)

    # Get a batch of training data
    images, labels = next(iter(train_loader))

    print(f"Images batch shape: {images.size()}")
    print(f"Labels batch shape: {labels.size()}")
    
    # Check the range of pixel values
    print(f"Min pixel value: {images.min()}")
    print(f"Max pixel value: {images.max()}")
    
    # Check a single image and label
    import matplotlib.pyplot as plt
    
    # Since we normalized to [-1, 1], we need to un-normalize to [0, 1] for display
    def imshow(img):
        img = img / 2 + 0.5     # unnormalize
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    # show images
    imshow(images[0])
    print(f"Label: {labels[0]}")
