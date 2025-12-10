#!/usr/bin/env python3
"""
Parse SLURM job output files to extract model hyperparameters and performance metrics.
"""

import os
import re
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List


def parse_job_file(filepath: Path) -> Optional[Dict]:
    """
    Parse a job output file to extract model hyperparameters and accuracies.
    
    Args:
        filepath: Path to the job output file
        
    Returns:
        Dictionary with extracted values, or None if parsing fails
    """
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Initialize results
        result = {
            'file': str(filepath),
            'star': None,
            'edges': None,
            'sizes': None,
            'contrast': None,
            'best_val_acc': None,
            'test_acc': None
        }
        
        # Extract hyperparameters from Seg Model path
        seg_model_match = re.search(r'Seg Model:\s+(.+?)(?:\n|$)', content)
        if seg_model_match:
            seg_model_path = seg_model_match.group(1)
            
            # Extract star value
            star_match = re.search(r'star=([0-9.]+)', seg_model_path)
            if star_match:
                result['star'] = float(star_match.group(1))
            
            # Extract edges value
            edges_match = re.search(r'edges=([0-9.]+)', seg_model_path)
            if edges_match:
                result['edges'] = float(edges_match.group(1))
            
            # Extract sizes value
            sizes_match = re.search(r'sizes=([0-9.]+)', seg_model_path)
            if sizes_match:
                result['sizes'] = float(sizes_match.group(1))
            
            # Extract contrast value
            contrast_match = re.search(r'contrast=([0-9.]+)', seg_model_path)
            if contrast_match:
                result['contrast'] = float(contrast_match.group(1))
        
        # Extract best validation accuracy (last saved model is the best)
        val_acc_matches = re.findall(r'-> Saved best model \(val acc: ([0-9.]+)%\)', content)
        if val_acc_matches:
            result['best_val_acc'] = float(val_acc_matches[-1])
        
        # Extract test accuracy
        test_acc_match = re.search(r'Test Results:.*?Accuracy: ([0-9.]+)%', content, re.DOTALL)
        if test_acc_match:
            result['test_acc'] = float(test_acc_match.group(1))
        
        # Only return if we found at least some hyperparameters and test accuracy
        if result['test_acc'] is not None:
            return result
        else:
            print(f"  ⚠️  No test accuracy found in {filepath.name}")
            return None
    
    except Exception as e:
        print(f"  ❌ Error parsing {filepath.name}: {e}")
        return None


def find_and_parse_job_files(target_dir: str, output_csv: str = 'model_results.csv') -> pd.DataFrame:
    """
    Recursively find all job_*.out files and parse them.
    
    Args:
        target_dir: Directory to search recursively
        output_csv: Output CSV filename
        
    Returns:
        DataFrame with all parsed results
    """
    target_path = Path(target_dir)
    
    if not target_path.exists():
        raise ValueError(f"Target directory does not exist: {target_dir}")
    
    # Find all job_*.out files recursively
    print(f"Searching for job_*.out files in {target_dir}...")
    job_files = list(target_path.rglob('job_*.out'))
    
    print(f"Found {len(job_files)} job files\n")
    
    # Parse each file
    results = []
    for i, job_file in enumerate(job_files, 1):
        print(f"[{i}/{len(job_files)}] Parsing {job_file.name}...")
        parsed = parse_job_file(job_file)
        if parsed:
            results.append(parsed)
            print(f"  ✓ Extracted: star={parsed['star']}, edges={parsed['edges']}, "
                  f"sizes={parsed['sizes']}, contrast={parsed['contrast']}, "
                  f"val_acc={parsed['best_val_acc']:.2f}%, test_acc={parsed['test_acc']:.2f}%")
    
    if not results:
        print("\n❌ No valid results found!")
        return pd.DataFrame()
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Sort by test accuracy (descending)
    df = df.sort_values('test_acc', ascending=False)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"\n✓ Saved {len(df)} results to {output_csv}")
    
    # Display summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total models parsed: {len(df)}")
    print(f"Best test accuracy: {df['test_acc'].max():.2f}%")
    print(f"Mean test accuracy: {df['test_acc'].mean():.2f}%")
    print(f"Worst test accuracy: {df['test_acc'].min():.2f}%")
    
    # Display top 10
    print("\n" + "="*80)
    print("TOP 10 MODELS BY TEST ACCURACY")
    print("="*80)
    top10 = df.head(10)[['star', 'edges', 'sizes', 'contrast', 'best_val_acc', 'test_acc']].copy()
    print(top10.to_string(index=False))
    
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Parse SLURM job output files for model results')
    parser.add_argument('--target_dir', type=str, 
                        help='Directory to search for job_*.out files')
    parser.add_argument('--output', '-o', type=str, default='model_results.csv',
                        help='Output CSV filename (default: model_results.csv)')
    
    args = parser.parse_args()
    
    df = find_and_parse_job_files(args.target_dir, args.output)