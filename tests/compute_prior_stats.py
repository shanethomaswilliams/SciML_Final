"""
Compute biophysical prior statistics from training data.

This script analyzes your training masks and images to determine appropriate
values for:
    - size_mean, size_std: Expected lesion size as fraction of image
    - aspect_mean, aspect_std: Expected aspect ratio (width/height)
    - contrast_margin: Minimum intensity contrast between lesion and skin

Usage:
    python compute_prior_stats.py \
        --images_dir /path/to/training/images \
        --masks_dir /path/to/training/masks \
        --image_size 256
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt


def load_image(path, size=None):
    """Load image as numpy array."""
    img = Image.open(path).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.array(img) / 255.0  # Normalize to [0, 1]


def load_mask(path, size=None):
    """Load mask as binary numpy array."""
    mask = Image.open(path).convert('L')
    if size is not None:
        mask = mask.resize((size, size), Image.NEAREST)
    mask = np.array(mask)
    # Binarize (handle both 0/255 and 0/1 masks)
    return (mask > 127).astype(np.float32)


def compute_size(mask):
    """Compute lesion size as fraction of image."""
    return mask.sum() / mask.size


def compute_aspect_ratio(mask):
    """Compute aspect ratio (width/height) from bounding box."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not rows.any() or not cols.any():
        return None  # Empty mask
    
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    height = rmax - rmin + 1
    width = cmax - cmin + 1
    
    return width / height


def compute_contrast(image, mask):
    """
    Compute intensity contrast between lesion and surrounding skin.
    
    Returns:
        contrast: |mean_inside - mean_outside| for grayscale
        contrast_rgb: tuple of contrasts for R, G, B channels
    """
    # Convert to grayscale
    if image.ndim == 3:
        gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    else:
        gray = image
    
    mask_bool = mask > 0.5
    
    if mask_bool.sum() == 0 or (~mask_bool).sum() == 0:
        return None, None
    
    # Grayscale contrast
    inside_mean = gray[mask_bool].mean()
    outside_mean = gray[~mask_bool].mean()
    contrast = abs(inside_mean - outside_mean)
    
    # Per-channel contrast (for RGB)
    if image.ndim == 3:
        contrast_rgb = []
        for c in range(3):
            inside_c = image[:, :, c][mask_bool].mean()
            outside_c = image[:, :, c][~mask_bool].mean()
            contrast_rgb.append(abs(inside_c - outside_c))
        contrast_rgb = tuple(contrast_rgb)
    else:
        contrast_rgb = (contrast, contrast, contrast)
    
    return contrast, contrast_rgb


def compute_boundary_contrast(image, mask, boundary_width=5):
    """
    Compute contrast specifically at the lesion boundary.
    
    This is more relevant for the edge-aware loss.
    """
    from scipy import ndimage
    
    # Dilate and erode to get boundary region
    dilated = ndimage.binary_dilation(mask > 0.5, iterations=boundary_width)
    eroded = ndimage.binary_erosion(mask > 0.5, iterations=boundary_width)
    
    inner_ring = (mask > 0.5) & ~eroded
    outer_ring = dilated & ~(mask > 0.5)
    
    if inner_ring.sum() == 0 or outer_ring.sum() == 0:
        return None
    
    # Grayscale
    if image.ndim == 3:
        gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    else:
        gray = image
    
    inner_mean = gray[inner_ring].mean()
    outer_mean = gray[outer_ring].mean()
    
    return abs(inner_mean - outer_mean)


def find_matching_pairs(images_dir, masks_dir):
    """Find matching image-mask pairs."""
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_files = [f for f in images_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    pairs = []
    for img_path in image_files:
        # Try to find matching mask
        base_name = img_path.stem
        
        # Common ISIC naming: image is ISIC_0000000.jpg, mask is ISIC_0000000_segmentation.png
        possible_mask_names = [
            f"{base_name}_segmentation.png",
            f"{base_name}_segmentation.jpg",
            f"{base_name}.png",
            f"{base_name}.jpg",
            f"{base_name}_mask.png",
            f"{base_name}_mask.jpg",
        ]
        
        mask_path = None
        for mask_name in possible_mask_names:
            candidate = masks_dir / mask_name
            if candidate.exists():
                mask_path = candidate
                break
        
        if mask_path is not None:
            pairs.append((img_path, mask_path))
    
    return pairs


def main():
    parser = argparse.ArgumentParser(description='Compute biophysical prior statistics')
    parser.add_argument('--images_dir', type=str, required=True,
                        help='Directory containing training images')
    parser.add_argument('--masks_dir', type=str, required=True,
                        help='Directory containing training masks')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Size to resize images (should match training)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process (None = all)')
    parser.add_argument('--save_plots', action='store_true',
                        help='Save distribution plots')
    parser.add_argument('--output_dir', type=str, default='/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs',
                        help='Directory to save plots')
    args = parser.parse_args()
    
    # Find image-mask pairs
    print("Finding image-mask pairs...")
    pairs = find_matching_pairs(args.images_dir, args.masks_dir)
    print(f"Found {len(pairs)} image-mask pairs")
    
    if len(pairs) == 0:
        print("ERROR: No matching pairs found!")
        print(f"  Images dir: {args.images_dir}")
        print(f"  Masks dir: {args.masks_dir}")
        return
    
    if args.max_samples is not None:
        pairs = pairs[:args.max_samples]
        print(f"Processing {len(pairs)} samples")
    
    # Collect statistics
    sizes = []
    aspect_ratios = []
    contrasts = []
    contrasts_r = []
    contrasts_g = []
    contrasts_b = []
    boundary_contrasts = []
    
    print("\nComputing statistics...")
    for img_path, mask_path in tqdm(pairs):
        try:
            image = load_image(img_path, args.image_size)
            mask = load_mask(mask_path, args.image_size)
            
            # Size
            size = compute_size(mask)
            if size > 0:  # Skip empty masks
                sizes.append(size)
            
            # Aspect ratio
            aspect = compute_aspect_ratio(mask)
            if aspect is not None:
                aspect_ratios.append(aspect)
            
            # Contrast
            contrast, contrast_rgb = compute_contrast(image, mask)
            if contrast is not None:
                contrasts.append(contrast)
                contrasts_r.append(contrast_rgb[0])
                contrasts_g.append(contrast_rgb[1])
                contrasts_b.append(contrast_rgb[2])
            
            # Boundary contrast
            try:
                boundary_contrast = compute_boundary_contrast(image, mask)
                if boundary_contrast is not None:
                    boundary_contrasts.append(boundary_contrast)
            except ImportError:
                pass  # scipy not available
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Convert to numpy arrays
    sizes = np.array(sizes)
    aspect_ratios = np.array(aspect_ratios)
    contrasts = np.array(contrasts)
    
    # Compute statistics
    print("\n" + "=" * 70)
    print("BIOPHYSICAL PRIOR STATISTICS")
    print("=" * 70)
    
    print("\n1. LESION SIZE (fraction of image)")
    print("-" * 40)
    print(f"   Mean:   {sizes.mean():.4f}")
    print(f"   Std:    {sizes.std():.4f}")
    print(f"   Median: {np.median(sizes):.4f}")
    print(f"   Min:    {sizes.min():.4f}")
    print(f"   Max:    {sizes.max():.4f}")
    print(f"   5th percentile:  {np.percentile(sizes, 5):.4f}")
    print(f"   95th percentile: {np.percentile(sizes, 95):.4f}")
    
    print("\n2. ASPECT RATIO (width / height)")
    print("-" * 40)
    print(f"   Mean:   {aspect_ratios.mean():.4f}")
    print(f"   Std:    {aspect_ratios.std():.4f}")
    print(f"   Median: {np.median(aspect_ratios):.4f}")
    print(f"   Min:    {aspect_ratios.min():.4f}")
    print(f"   Max:    {aspect_ratios.max():.4f}")
    
    # Log-space statistics (more appropriate for ratios)
    log_aspects = np.log(aspect_ratios)
    print(f"\n   Log-space mean: {log_aspects.mean():.4f}")
    print(f"   Log-space std:  {log_aspects.std():.4f}")
    
    print("\n3. INTENSITY CONTRAST (inside vs outside)")
    print("-" * 40)
    print(f"   Mean:   {contrasts.mean():.4f}")
    print(f"   Std:    {contrasts.std():.4f}")
    print(f"   Median: {np.median(contrasts):.4f}")
    print(f"   Min:    {contrasts.min():.4f}")
    print(f"   Max:    {contrasts.max():.4f}")
    print(f"   5th percentile:  {np.percentile(contrasts, 5):.4f}")
    print(f"   10th percentile: {np.percentile(contrasts, 10):.4f}")
    
    if len(boundary_contrasts) > 0:
        boundary_contrasts = np.array(boundary_contrasts)
        print("\n4. BOUNDARY CONTRAST (inner ring vs outer ring)")
        print("-" * 40)
        print(f"   Mean:   {boundary_contrasts.mean():.4f}")
        print(f"   Std:    {boundary_contrasts.std():.4f}")
        print(f"   Median: {np.median(boundary_contrasts):.4f}")
        print(f"   5th percentile:  {np.percentile(boundary_contrasts, 5):.4f}")
    
    # Recommended values
    print("\n" + "=" * 70)
    print("RECOMMENDED PARAMETER VALUES")
    print("=" * 70)
    
    # Use robust estimates
    size_mean = np.median(sizes)
    size_std = np.std(sizes) * 1.5  # Slightly wider to be permissive
    
    aspect_mean = np.exp(np.median(log_aspects))  # Geometric median
    aspect_std = np.std(log_aspects) * 1.5
    
    # For contrast margin, use a low percentile (we want to penalize very low contrast)
    contrast_margin = np.percentile(contrasts, 10)
    
    print(f"""
    # Size prior (fraction of image)
    --size_mean {size_mean:.4f}
    --size_std {size_std:.4f}
    
    # Aspect ratio prior  
    --aspect_mean {aspect_mean:.4f}
    --aspect_std {aspect_std:.4f}
    
    # Contrast margin (10th percentile - penalize below this)
    --contrast_margin {contrast_margin:.4f}
    
    # Full command line addition:
    --size_mean {size_mean:.4f} --size_std {size_std:.4f} --aspect_mean {aspect_mean:.4f} --contrast_margin {contrast_margin:.4f}
    """)
    
    # Optional: Save plots
    if args.save_plots:
        os.makedirs(args.output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Size distribution
        axes[0, 0].hist(sizes, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(size_mean, color='r', linestyle='--', label=f'Mean: {size_mean:.4f}')
        axes[0, 0].axvline(size_mean - size_std, color='r', linestyle=':', alpha=0.5)
        axes[0, 0].axvline(size_mean + size_std, color='r', linestyle=':', alpha=0.5)
        axes[0, 0].set_xlabel('Size (fraction of image)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Lesion Size Distribution')
        axes[0, 0].legend()
        
        # Aspect ratio distribution
        axes[0, 1].hist(aspect_ratios, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(aspect_mean, color='r', linestyle='--', label=f'Mean: {aspect_mean:.4f}')
        axes[0, 1].set_xlabel('Aspect Ratio (width/height)')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Aspect Ratio Distribution')
        axes[0, 1].legend()
        
        # Log aspect ratio
        axes[1, 0].hist(log_aspects, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(log_aspects.mean(), color='r', linestyle='--', 
                          label=f'Mean: {log_aspects.mean():.4f}')
        axes[1, 0].set_xlabel('Log Aspect Ratio')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Log Aspect Ratio Distribution')
        axes[1, 0].legend()
        
        # Contrast distribution
        axes[1, 1].hist(contrasts, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 1].axvline(contrast_margin, color='r', linestyle='--', 
                          label=f'Margin (10th %ile): {contrast_margin:.4f}')
        axes[1, 1].axvline(contrasts.mean(), color='g', linestyle='--', 
                          label=f'Mean: {contrasts.mean():.4f}')
        axes[1, 1].set_xlabel('Contrast')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Intensity Contrast Distribution')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plot_path = os.path.join(args.output_dir, 'prior_statistics.png')
        plt.savefig(plot_path, dpi=150)
        print(f"\nSaved distribution plots to: {plot_path}")
        
        # Also save raw statistics to CSV
        import pandas as pd
        stats_df = pd.DataFrame({
            'size': sizes,
        })
        # Pad shorter arrays
        max_len = len(sizes)
        aspect_padded = np.pad(aspect_ratios, (0, max_len - len(aspect_ratios)), 
                               constant_values=np.nan)
        contrast_padded = np.pad(contrasts, (0, max_len - len(contrasts)), 
                                 constant_values=np.nan)
        stats_df['aspect_ratio'] = aspect_padded[:max_len]
        stats_df['contrast'] = contrast_padded[:max_len]
        
        csv_path = os.path.join(args.output_dir, 'prior_statistics.csv')
        stats_df.to_csv(csv_path, index=False)
        print(f"Saved raw statistics to: {csv_path}")


if __name__ == "__main__":
    main()