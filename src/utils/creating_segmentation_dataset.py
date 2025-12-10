import os
import random
from pathlib import Path
from typing import Callable, Optional, Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
import pandas as pd
import numpy as np



class ISIC2018SegmentationDataset(Dataset):
    """
    PyTorch Dataset for ISIC 2018 Task 1 (Lesion Segmentation).
    
    Args:
        images_dir: Path to directory containing input images (.jpg)
        masks_dir: Path to directory containing segmentation masks (.png)
        image_size: Target size for resizing (H, W). Default (256, 256)
        transform: Optional additional transforms for images
        mask_transform: Optional additional transforms for masks
        joint_transform: Optional transforms applied to both image and mask together
                        (useful for data augmentation like random crops/flips)
    """
    
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        joint_transform: Optional[Callable] = None,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.transform = transform
        self.mask_transform = mask_transform
        self.joint_transform = joint_transform
        
        # Collect all image files and verify corresponding masks exist
        self.image_files = sorted(self.images_dir.glob("*.jpg"))
        
        # Verify masks exist for all images
        self.valid_samples = []
        for img_path in self.image_files:
            # ISIC mask naming convention: ISIC_XXXXXXX_segmentation.png
            mask_name = img_path.stem + "_segmentation.png"
            mask_path = self.masks_dir / mask_name
            if mask_path.exists():
                self.valid_samples.append((img_path, mask_path))
            else:
                print(f"Warning: No mask found for {img_path.name}")
        
        if len(self.valid_samples) == 0:
            raise RuntimeError(
                f"No valid image-mask pairs found.\n"
                f"Images dir: {images_dir}\n"
                f"Masks dir: {masks_dir}"
            )
        
        print(f"Found {len(self.valid_samples)} valid image-mask pairs")
        
        # Default normalization (ImageNet stats, standard for pretrained models)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    def __len__(self) -> int:
        return len(self.valid_samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.valid_samples[idx]
        
        # Load image and mask
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # Grayscale
        
        # Apply joint transforms (e.g., random crop, flip) if provided
        if self.joint_transform is not None:
            image, mask = self.joint_transform(image, mask)
        
        # Resize to target size
        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.image_size, interpolation=TF.InterpolationMode.NEAREST)
        
        # Apply individual transforms
        if self.transform is not None:
            image = self.transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        
        # Convert to tensors
        image = TF.to_tensor(image)  # (3, H, W), range [0, 1]
        image = self.normalize(image)  # ImageNet normalization
        
        # Convert mask to class indices (0 = background, 1 = lesion)
        mask = torch.from_numpy(np.array(mask)).long()
        mask = (mask > 127).long()  # Binarize: 255 -> 1, 0 -> 0
        
        return image, mask

def create_classification_segmentations_dataset(model, dataloader):
    """
    Creates a new dataset pairing original images with model-generated segmentation masks.
    
    Args:
        model: Trained segmentation model
        dataloader: Original dataloader with images
        
    Returns:
        New DataLoader yielding (image, segmentation_mask) pairs
    """
    import torch
    from torch.utils.data import Dataset, DataLoader
    
    # Set model to evaluation mode
    model.eval()
    device = next(model.parameters()).device
    
    # Collect all images and generated segmentations
    all_images = []
    all_segmentations = []
    
    print("Generating segmentations...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            # Handle different batch formats (images only vs (images, labels))
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch
            
            images = images.to(device)
            
            # Generate segmentation masks
            outputs = model(images)
            
            # Handle different model output formats
            if isinstance(outputs, dict):
                segmentations = outputs['out']  # DeepLabV3 returns dict with 'out'
            else:
                segmentations = outputs
            
            # Convert logits to predicted masks
            if segmentations.shape[1] > 1:  # Multi-class segmentation
                segmentations = torch.argmax(segmentations, dim=1, keepdim=True)
            else:  # Binary segmentation
                segmentations = (torch.sigmoid(segmentations) > 0.5).float()
            
            # Move to CPU to save GPU memory
            all_images.append(images.cpu())
            all_segmentations.append(segmentations.cpu())
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(dataloader)} batches")
    
    # Concatenate all batches
    all_images = torch.cat(all_images, dim=0)
    all_segmentations = torch.cat(all_segmentations, dim=0)
    
    print(f"Created dataset with {len(all_images)} image-segmentation pairs")
    
    # Create new dataset class
    class ImageSegmentationDataset(Dataset):
        def __init__(self, images, segmentations):
            self.images = images
            self.segmentations = segmentations
        
        def __len__(self):
            return len(self.images)
        
        def __getitem__(self, idx):
            return self.images[idx], self.segmentations[idx]
    
    # Create dataset and dataloader
    dataset = ImageSegmentationDataset(all_images, all_segmentations)
    new_dataloader = DataLoader(
        dataset,
        batch_size=dataloader.batch_size,
        shuffle=False,  # Maintain order by default
        num_workers=0,  # Data already in memory
        pin_memory=True
    )
    
    return new_dataloader

import os
import random
from pathlib import Path
from typing import Callable, Optional, Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
import pandas as pd
import numpy as np


class ISICClassificationDataset(Dataset):
    """
    PyTorch Dataset for ISIC classification with one-hot encoded labels from CSV.
    
    CSV Format:
        Column 0: image filename (e.g., "ISIC_0000000.jpg")
        Columns 1-N: one-hot encoded labels (exactly one column is 1.0, rest are 0.0)
    
    Example CSV:
        image,MEL,NV,BCC,AK,BKL,DF,VASC
        ISIC_0000000.jpg,0.0,1.0,0.0,0.0,0.0,0.0,0.0
        ISIC_0000001.jpg,1.0,0.0,0.0,0.0,0.0,0.0,0.0
    
    Args:
        images_dir: Path to directory containing images
        csv_path: Path to CSV file with labels
        image_size: Target size for resizing (H, W). Default (256, 256)
        transform: Optional additional transforms for images
        augment: Whether to apply data augmentation
    """
    
    def __init__(
        self,
        images_dir: str,
        csv_path: str,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        augment: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.transform = transform
        self.augment = augment
        
        # Read CSV
        self.df = pd.read_csv(csv_path)
        
        # First column is filename, rest are one-hot labels
        self.filename_col = self.df.columns[0]
        self.label_cols = self.df.columns[1:].tolist()
        self.num_classes = len(self.label_cols)
        
        print(f"Dataset info:")
        print(f"  Total samples: {len(self.df)}")
        print(f"  Number of classes: {self.num_classes}")
        print(f"  Class names: {self.label_cols}")
        
        # Verify one-hot encoding
        label_matrix = self.df[self.label_cols].values
        row_sums = label_matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError(
                "Invalid one-hot encoding: Each row must have exactly one 1.0 and rest 0.0"
            )
        
        # Convert one-hot to class indices
        self.labels = np.argmax(label_matrix, axis=1)
        
        # Class distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        print(f"\n  Class distribution:")
        for cls_idx, count in zip(unique, counts):
            print(f"    {self.label_cols[cls_idx]}: {count} ({100*count/len(self.df):.1f}%)")
        
        # Verify all images exist
        self.valid_samples = []
        missing_count = 0
        for idx, row in self.df.iterrows():
            filename = row[self.filename_col]
            img_path = self.images_dir / f"{filename}.jpg"
            
            if img_path.exists():
                self.valid_samples.append((img_path, self.labels[idx]))
            else:
                missing_count += 1
                if missing_count <= 5:  # Only print first 5 missing
                    print(f"Warning: Image not found: {img_path}")
        
        if missing_count > 5:
            print(f"Warning: {missing_count - 5} more images not found")
        
        if len(self.valid_samples) == 0:
            raise RuntimeError(
                f"No valid images found.\n"
                f"Images dir: {images_dir}\n"
                f"CSV path: {csv_path}"
            )
        
        print(f"\n  Valid samples: {len(self.valid_samples)}/{len(self.df)}")
        
        # Default normalization (ImageNet stats)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # Augmentation transforms (only for training)
        if self.augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15, interpolation=TF.InterpolationMode.BILINEAR),
                # Optional: Add more augmentations
                # transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            ])
        else:
            self.aug_transform = None
    
    def __len__(self) -> int:
        return len(self.valid_samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.valid_samples[idx]
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        
        # Apply augmentation before resize (if enabled)
        if self.aug_transform is not None:
            image = self.aug_transform(image)
        
        # Resize to target size
        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        
        # Apply additional transforms if provided
        if self.transform is not None:
            image = self.transform(image)
        
        # Convert to tensor and normalize
        image = TF.to_tensor(image)  # (3, H, W), range [0, 1]
        image = self.normalize(image)
        
        # Convert label to tensor
        label = torch.tensor(label, dtype=torch.long)
        
        return image, label


class FastClassificationAugmentation:
    """
    FAST augmentation for classification - flips only!
    Faster alternative to transforms.Compose for training.
    """
    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.5,
    ):
        self.h_flip = horizontal_flip_prob
        self.v_flip = vertical_flip_prob
    
    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.h_flip:
            image = TF.hflip(image)
        
        if random.random() < self.v_flip:
            image = TF.vflip(image)
        
        return image


def create_isic_classification_dataloaders(
    train_images_dir: str,
    train_csv_path: str,
    val_images_dir: str,
    val_csv_path: str,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_train: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, int, List[str]]:
    """
    Create training and validation DataLoaders for ISIC classification.
    
    Args:
        train_images_dir: Path to training images directory
        train_csv_path: Path to training CSV with one-hot labels
        val_images_dir: Path to validation images directory
        val_csv_path: Path to validation CSV with one-hot labels
        image_size: Target image size (H, W)
        batch_size: Batch size for both loaders
        num_workers: Number of worker processes for data loading
        pin_memory: Pin memory for faster GPU transfer
        augment_train: Whether to apply data augmentation to training set
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_loader, val_loader, num_classes, class_names)
    
    Example:
        >>> train_loader, val_loader, num_classes, class_names = create_isic_classification_dataloaders(
        ...     train_images_dir="data/ISIC2018_Task3_Training_Input",
        ...     train_csv_path="data/ISIC2018_Task3_Training_GroundTruth.csv",
        ...     val_images_dir="data/ISIC2018_Task3_Validation_Input",
        ...     val_csv_path="data/ISIC2018_Task3_Validation_GroundTruth.csv",
        ...     batch_size=32,
        ... )
    """
    # Set seed for reproducibility
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # Create datasets
    print("="*80)
    print("CREATING TRAINING DATASET")
    print("="*80)
    train_dataset = ISICClassificationDataset(
        images_dir=train_images_dir,
        csv_path=train_csv_path,
        image_size=image_size,
        augment=augment_train,
    )
    
    print("\n" + "="*80)
    print("CREATING VALIDATION DATASET")
    print("="*80)
    val_dataset = ISICClassificationDataset(
        images_dir=val_images_dir,
        csv_path=val_csv_path,
        image_size=image_size,
        augment=False,  # No augmentation for validation
    )
    
    # Verify same number of classes
    if train_dataset.num_classes != val_dataset.num_classes:
        raise ValueError(
            f"Mismatch in number of classes: "
            f"train={train_dataset.num_classes}, val={val_dataset.num_classes}"
        )
    
    # Verify same class names
    if train_dataset.label_cols != val_dataset.label_cols:
        raise ValueError(
            f"Mismatch in class names: "
            f"train={train_dataset.label_cols}, val={val_dataset.label_cols}"
        )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # Drop incomplete batches for stable training
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    
    print("\n" + "="*80)
    print("DATALOADERS CREATED")
    print("="*80)
    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size:         {batch_size}")
    print(f"Image size:         {image_size}")
    print(f"Number of classes:  {train_dataset.num_classes}")
    print(f"Class names:        {train_dataset.label_cols}")
    print("="*80 + "\n")
    
    return train_loader, val_loader, train_dataset.num_classes, train_dataset.label_cols


def create_test_classification_dataloader(
    images_dir: str,
    csv_path: str,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, int, List[str]]:
    """
    Create a test DataLoader for ISIC classification.
    No augmentation is applied.
    
    Args:
        images_dir: Path to test images directory
        csv_path: Path to test CSV with one-hot labels
        image_size: Target image size (H, W)
        batch_size: Batch size
        num_workers: Number of worker processes
        pin_memory: Pin memory for faster GPU transfer
    
    Returns:
        Tuple of (test_loader, num_classes, class_names)
    """
    print("="*80)
    print("CREATING TEST DATASET")
    print("="*80)
    
    test_dataset = ISICClassificationDataset(
        images_dir=images_dir,
        csv_path=csv_path,
        image_size=image_size,
        augment=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    
    print("\n" + "="*80)
    print("TEST DATALOADER CREATED")
    print("="*80)
    print(f"Test samples:      {len(test_dataset)}")
    print(f"Batch size:        {batch_size}")
    print(f"Image size:        {image_size}")
    print(f"Number of classes: {test_dataset.num_classes}")
    print(f"Class names:       {test_dataset.label_cols}")
    print("="*80 + "\n")
    
    return test_loader, test_dataset.num_classes, test_dataset.label_cols


def main():
    # ============================================================
    # Create classification dataloaders
    # ============================================================
    train_loader, val_loader, num_classes, class_names = create_isic_classification_dataloaders(
        train_images_dir="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task3_Training_Input",
        train_csv_path="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv",
        val_images_dir="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/val/ISIC2018_Task3_Validation_Input",
        val_csv_path="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/val/ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv",
        seg_model=seg_model
        image_size=(256, 256),
        batch_size=64,
        augment_train=True,
    )

if __name__ == "__main__":
    main()