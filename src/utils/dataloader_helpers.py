import os
import random
from pathlib import Path
from typing import Callable, Optional, Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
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

class JointTransform:
    """
    FAST joint transforms for image and mask.
    Only includes operations that are:
    1. Fast (no ColorJitter, no complex affine)
    2. Preserve spatial correspondence between image and mask
    """
    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.5,
        rotation_degrees: int = 15,
        color_jitter: bool = False,  # DISABLE by default - it's slow!
    ):
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_degrees = rotation_degrees
        self.color_jitter = color_jitter
        
        # Only create ColorJitter if needed (it's slow)
        if self.color_jitter:
            self.color_transform = transforms.ColorJitter(
                brightness=0.1,  # Reduced from typical 0.2
                contrast=0.1,    # Reduced from typical 0.2
                saturation=0.1,  # Reduced from typical 0.2
                hue=0.05         # Reduced from typical 0.1
            )
    
    def __call__(self, image: Image.Image, mask: Image.Image):
        """Apply transforms to both image and mask."""
        
        # 1. Horizontal flip (FAST - just array indexing)
        if random.random() < self.horizontal_flip_prob:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        # 2. Vertical flip (FAST - just array indexing)
        if random.random() < self.vertical_flip_prob:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        
        # 3. Rotation (MODERATELY FAST - keep small angles!)
        if self.rotation_degrees > 0:
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
        
        # 4. Color jitter (SLOW - only apply to image, not mask)
        # SKIP THIS IN PRODUCTION FOR SPEED!
        if self.color_jitter:
            image = self.color_transform(image)
        
        return image, mask

class FastJointTransform:
    """
    ULTRA-FAST transforms - flips only!
    Flips are ~10x faster than rotations or color jitter.
    """
    def __init__(self, horizontal_flip_prob=0.5, vertical_flip_prob=0.5):
        self.h_flip = horizontal_flip_prob
        self.v_flip = vertical_flip_prob
    
    def __call__(self, image: Image.Image, mask: Image.Image):
        if random.random() < self.h_flip:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        if random.random() < self.v_flip:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        
        return image, mask


def create_isic_dataloaders(
    train_images_dir: str,
    train_masks_dir: str,
    val_images_dir: str,
    val_masks_dir: str,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_train: bool = True,
    seed: int = 42,
    extra_val_from_train: int = 0,  # NEW: number of train samples to move to val
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders for ISIC 2018 segmentation.
    
    Args:
        train_images_dir: Path to training input images directory
        train_masks_dir: Path to training segmentation masks directory
        val_images_dir: Path to validation input images directory
        val_masks_dir: Path to validation segmentation masks directory
        image_size: Target image size (H, W)
        batch_size: Batch size for both loaders
        num_workers: Number of worker processes for data loading
        pin_memory: Pin memory for faster GPU transfer
        augment_train: Whether to apply data augmentation to training set
        seed: Random seed for reproducible splits
        extra_val_from_train: Number of training samples to hold out for validation
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    from torch.utils.data import Subset, ConcatDataset
    
    # Set seed for reproducibility
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # Training augmentation
    train_joint_transform = None
    if augment_train:
        train_joint_transform = FastJointTransform(
            horizontal_flip_prob=0.5,
            vertical_flip_prob=0.5,
        )
    
    # Create full training dataset (with augmentation)
    full_train_dataset = ISIC2018SegmentationDataset(
        images_dir=train_images_dir,
        masks_dir=train_masks_dir,
        image_size=image_size,
        joint_transform=train_joint_transform,
    )
    
    # Create validation dataset from val directory (no augmentation)
    val_dataset = ISIC2018SegmentationDataset(
        images_dir=val_images_dir,
        masks_dir=val_masks_dir,
        image_size=image_size,
        joint_transform=None,
    )
    
    # Split some training data to validation if requested
    if extra_val_from_train > 0:
        n_train = len(full_train_dataset)
        
        if extra_val_from_train >= n_train:
            raise ValueError(
                f"extra_val_from_train ({extra_val_from_train}) must be less than "
                f"total training samples ({n_train})"
            )
        
        # Random permutation of indices
        indices = np.random.permutation(n_train)
        val_indices = indices[:extra_val_from_train]
        train_indices = indices[extra_val_from_train:]
        
        # Create a NON-AUGMENTED version of training data for the val split
        train_for_val_dataset = ISIC2018SegmentationDataset(
            images_dir=train_images_dir,
            masks_dir=train_masks_dir,
            image_size=image_size,
            joint_transform=None,  # No augmentation for validation!
        )
        
        # Subset the datasets
        train_dataset = Subset(full_train_dataset, train_indices.tolist())
        extra_val_dataset = Subset(train_for_val_dataset, val_indices.tolist())
        
        # Combine original val with extra val samples
        val_dataset = ConcatDataset([val_dataset, extra_val_dataset])
        
        print(f"Split {extra_val_from_train} samples from train to val")
    else:
        train_dataset = full_train_dataset
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    
    print(f"Created DataLoaders:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {image_size}")
    
    return train_loader, val_loader

def create_test_dataloader(
    images_dir: str,
    masks_dir: str,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a test DataLoader for ISIC 2018 segmentation.
    No augmentation is applied.
    
    Args:
        images_dir: Path to test images directory
        masks_dir: Path to test masks directory
        image_size: Target image size (H, W)
        batch_size: Batch size
        num_workers: Number of worker processes
        pin_memory: Pin memory for faster GPU transfer
    
    Returns:
        Test DataLoader
    """
    test_dataset = ISIC2018SegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=image_size,
        joint_transform=None,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    
    print(f"Created test DataLoader with {len(test_dataset)} samples")
    
    return test_loader

"""
ISIC 2018 Challenge 3 DataLoader with Segmentation Mask Generation

This module provides a PyTorch Dataset that:
1. Loads images from a folder
2. Generates segmentation masks using YOUR provided segmentation model
3. Loads one-hot encoded class labels from a CSV file
4. Caches all masks in memory during initialization
"""

import os
from pathlib import Path
from typing import Optional, Callable, Tuple, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm


class ISIC2018Dataset(Dataset):
    """
    PyTorch Dataset for ISIC 2018 Challenge 3.
    
    Loads images, generates segmentation masks via YOUR model,
    and provides one-hot encoded class labels.
    
    ISIC 2018 Challenge 3 Classes:
        - MEL: Melanoma
        - NV: Melanocytic nevus
        - BCC: Basal cell carcinoma
        - AKIEC: Actinic keratosis / Bowen's disease
        - BKL: Benign keratosis
        - DF: Dermatofibroma
        - VASC: Vascular lesion
    
    Args:
        image_dir: Path to directory containing images
        csv_path: Path to CSV with one-hot encoded labels
        seg_model: Your segmentation model. Should take (B, C, H, W) tensor and output (B, 1, H, W) or (B, H, W) mask
        seg_transform: Transform to apply to images before feeding to seg_model
        image_transform: Transform for images returned by __getitem__
        mask_transform: Transform for masks returned by __getitem__
        target_size: Size to resize images/masks to (height, width)
        device: Device for segmentation model inference
        threshold: Threshold for binarizing segmentation output (if model outputs probabilities)
    """
    
    # ISIC 2018 Challenge 3 class names in standard order
    CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
    
    def __init__(
        self,
        image_dir: str,
        csv_path: str,
        seg_model: torch.nn.Module,
        seg_transform: Optional[Callable] = None,
        image_transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (256, 256),
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        threshold: float = 0.5,
    ):
        self.image_dir = Path(image_dir)
        self.target_size = target_size
        self.device = device
        self.threshold = threshold
        
        # Load CSV with one-hot encoded labels
        self.labels_df = pd.read_csv(csv_path)
        
        # Determine image name column (usually first column or 'image')
        self.image_col = self._find_image_column()
        
        # Get list of valid image files that exist and have labels
        self.image_names = self._get_valid_images()
        
        # Set up transforms
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        
        # Transform for segmentation model input
        if seg_transform is not None:
            self.seg_transform = seg_transform
        else:
            # Default: resize, to tensor, normalize with ImageNet stats
            self.seg_transform = transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        
        # Store segmentation model
        self.seg_model = seg_model.to(self.device)
        self.seg_model.eval()
        
        # Cache for masks - populated during init
        self.mask_cache: Dict[str, torch.Tensor] = {}
        
        # Generate all masks now
        self._precompute_masks()
    
    def _find_image_column(self) -> str:
        """Find the column containing image names."""
        possible_names = ['image', 'image_id', 'Image', 'IMAGE', 'filename', 'name']
        for name in possible_names:
            if name in self.labels_df.columns:
                return name
        # Assume first column if no match
        return self.labels_df.columns[0]
    
    def _get_valid_images(self) -> List[str]:
        """Get list of images that exist in both folder and CSV."""
        # Get all image files in directory
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        dir_images = {
            f.stem: f.name 
            for f in self.image_dir.iterdir() 
            if f.suffix.lower() in valid_extensions
        }
        
        # Get image names from CSV (without extension)
        csv_images = set(self.labels_df[self.image_col].astype(str))
        
        # Find intersection
        valid_names = []
        for name in csv_images:
            # Remove extension if present in CSV
            name_stem = Path(name).stem
            if name_stem in dir_images:
                valid_names.append(name_stem)
        
        print(f"Found {len(valid_names)} valid images (in both folder and CSV)")
        return sorted(valid_names)
    
    def _generate_mask(self, image: Image.Image) -> torch.Tensor:
        """Generate segmentation mask for a single image using seg_model."""
        # Preprocess image for segmentation model
        input_tensor = self.seg_transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.seg_model(input_tensor)
            
            # Handle different output formats
            if isinstance(output, dict):
                # Some models (e.g., DeepLabV3) return dict with 'out' key
                output = output['out']
            
            # Handle output shape: (B, C, H, W) or (B, H, W)
            if output.dim() == 4:
                # If multi-channel, take first channel or argmax
                if output.shape[1] == 1:
                    mask = output.squeeze(1)  # (B, H, W)
                else:
                    # Multi-class: take argmax or use sigmoid on first channel
                    mask = torch.sigmoid(output[:, 0])  # Assume channel 0 is foreground
            else:
                mask = output  # Already (B, H, W)
            
            # Apply threshold if output is probabilities
            if mask.max() <= 1.0:
                mask = (mask > self.threshold).float()
            else:
                # Already binary or class indices
                mask = (mask > 0).float()
        
        # Resize mask to target size if needed
        if mask.shape[-2:] != self.target_size:
            mask = torch.nn.functional.interpolate(
                mask.unsqueeze(1), 
                size=self.target_size, 
                mode='nearest'
            ).squeeze(1)
        
        return mask.squeeze(0).cpu()  # Return (H, W)
    
    def _precompute_masks(self):
        """Precompute and cache all segmentation masks."""
        print(f"Generating segmentation masks for {len(self.image_names)} images...")
        
        for name in tqdm(self.image_names, desc="Generating masks"):
            image_path = self._get_image_path(name)
            image = Image.open(image_path).convert('RGB')
            mask = self._generate_mask(image)
            self.mask_cache[name] = mask
        
        print(f"Cached {len(self.mask_cache)} masks in memory")
    
    def _get_image_path(self, name: str) -> Path:
        """Get full path to image file."""
        # Try common extensions
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG']:
            path = self.image_dir / f"{name}{ext}"
            if path.exists():
                return path
        raise FileNotFoundError(f"Image not found: {name}")
    
    def _get_label(self, name: str) -> torch.Tensor:
        """Get one-hot encoded label for an image."""
        row = self.labels_df[self.labels_df[self.image_col].astype(str).apply(lambda x: Path(x).stem) == name]
        
        if len(row) == 0:
            raise ValueError(f"No label found for image: {name}")
        
        # Extract one-hot vector (all columns except image column)
        label_cols = [c for c in self.labels_df.columns if c != self.image_col]
        
        # Ensure correct column order if CLASS_NAMES are present
        if all(c in label_cols for c in self.CLASS_NAMES):
            label_cols = self.CLASS_NAMES
        
        one_hot = row[label_cols].values[0].astype(np.float32)
        return torch.from_numpy(one_hot)
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            tuple: (image, mask, label)
                - image: torch.Tensor of shape (C, H, W)
                - mask: torch.Tensor of shape (H, W)
                - label: torch.Tensor of shape (num_classes,) one-hot encoded
        """
        name = self.image_names[idx]
        
        # Load image
        image_path = self._get_image_path(name)
        image = Image.open(image_path).convert('RGB')
        image = image.resize(self.target_size[::-1])  # PIL uses (W, H)
        
        # Get mask from cache
        mask = self.mask_cache[name]
        
        # Get label
        label = self._get_label(name)
        
        # Apply transforms
        if self.image_transform:
            image = self.image_transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        if self.mask_transform:
            mask = self.mask_transform(mask)
        
        return image, mask, label
    
    def get_class_name(self, idx: int) -> str:
        """Get class name from index."""
        return self.CLASS_NAMES[idx]
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get distribution of classes in the dataset."""
        distribution = {name: 0 for name in self.CLASS_NAMES}
        
        for name in self.image_names:
            label = self._get_label(name)
            class_idx = label.argmax().item()
            distribution[self.CLASS_NAMES[class_idx]] += 1
        
        return distribution


def create_classifier_isic_dataloaders(
    image_dir: str,
    csv_path: str,
    seg_model: torch.nn.Module,
    batch_size: int = 32,
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (256, 256),
    seg_transform: Optional[Callable] = None,
    seed: int = 42,
    augment_train: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders for ISIC 2018.
    
    Args:
        image_dir: Path to image directory
        csv_path: Path to labels CSV
        seg_model: Your segmentation model for generating masks
        batch_size: Batch size for DataLoaders
        train_split: Fraction of data for training
        val_split: Fraction of data for validation (rest is test)
        num_workers: Number of workers for DataLoader
        target_size: Image/mask size
        seg_transform: Transform for segmentation model input
        seed: Random seed for reproducibility
        augment_train: Whether to apply augmentation to training data
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Training transforms with augmentation
    if augment_train:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    # Validation/test transforms (no augmentation)
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create full dataset (masks generated here)
    full_dataset = ISIC2018Dataset(
        image_dir=image_dir,
        csv_path=csv_path,
        seg_model=seg_model,
        seg_transform=seg_transform,
        target_size=target_size,
    )
    
    # Split indices
    n_samples = len(full_dataset)
    indices = np.random.RandomState(seed).permutation(n_samples)
    
    train_end = int(train_split * n_samples)
    val_end = int((train_split + val_split) * n_samples)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    # Create subset datasets with appropriate transforms
    from torch.utils.data import Subset
    
    class SubsetWithTransform(Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset = dataset
            self.indices = indices
            self.transform = transform
        
        def __len__(self):
            return len(self.indices)
        
        def __getitem__(self, idx):
            image, mask, label = self.dataset[self.indices[idx]]
            return image, mask, label
    
    train_dataset = SubsetWithTransform(full_dataset, train_indices, train_transform)
    val_dataset = SubsetWithTransform(full_dataset, val_indices, eval_transform)
    test_dataset = SubsetWithTransform(full_dataset, test_indices, eval_transform)
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    print(f"Dataset splits: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


# # Example usage
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Example paths (adjust to your setup)
#     IMAGE_DIR = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task3_Training_Input"
#     CSV_PATH = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv"
    
#     # Load your segmentation model
#     # Example: a simple UNet or your trained DeepLabV3
#     seg_model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=True)

#     # Load the checkpoint dictionary
#     checkpoint = torch.load("/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.0001_l2sp=0.001_focal=0.0_ce=1.0_dice=0.0_star=0.1/evaluation/best_model.pth")

#     # Load the state dict from the checkpoint
#     seg_model.load_state_dict(checkpoint['model_state_dict'])

#     # Create dataset
#     dataset = ISIC2018Dataset(
#         image_dir=IMAGE_DIR,
#         csv_path=CSV_PATH,
#         seg_model=seg_model,
#         target_size=(256, 256),
#     )
    
#     print(f"Dataset size: {len(dataset)}")
#     print(f"Class distribution: {dataset.get_class_distribution()}")
    
#     # Test single sample
#     image, mask, label = dataset[0]
#     print(f"Image shape: {image.shape}")
#     print(f"Mask shape: {mask.shape}")
#     print(f"Label shape: {label.shape}")
#     print(f"Label: {label} -> {dataset.get_class_name(label.argmax().item())}")
