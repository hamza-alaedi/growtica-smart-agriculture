"""
Toxic Plant Dataset Reorganization Script
==========================================

This script reorganizes the toxic plant dataset from nested structure
(toxic_images/000/, nontoxic_images/000/) to flat 10-class structure
for proper multi-class classification.

Author: Claude
Date: 2025-12-24
"""

import os
import shutil
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

# INPUT: Original dataset with nested structure
BASE_DIR = r"D:\Senior Ai cores\Toxic & Weeds Plants Detection\tpc-imgs"

# OUTPUT: Flat 10-class structure
OUTPUT_DIR = r"D:\Senior Ai cores\Toxic & Weeds Plants Detection\tpc-imgs-10class"

# ============================================================
# SPECIES METADATA (From CSV files)
# ============================================================

TOXIC_SPECIES = {
    '000': {
        'common_name': 'Western_Poison_Oak',
        'scientific_name': 'Toxicodendron diversilobum',
        'toxicity': 'TOXIC'
    },
    '001': {
        'common_name': 'Eastern_Poison_Oak',
        'scientific_name': 'Toxicodendron pubescens',
        'toxicity': 'TOXIC'
    },
    '002': {
        'common_name': 'Eastern_Poison_Ivy',
        'scientific_name': 'Toxicodendron radicans',
        'toxicity': 'TOXIC'
    },
    '003': {
        'common_name': 'Western_Poison_Ivy',
        'scientific_name': 'Toxicodendron rydbergii',
        'toxicity': 'TOXIC'
    },
    '004': {
        'common_name': 'Poison_Sumac',
        'scientific_name': 'Toxicodendron vernix',
        'toxicity': 'TOXIC'
    }
}

NONTOXIC_SPECIES = {
    '000': {
        'common_name': 'Virginia_Creeper',
        'scientific_name': 'Parthenocissus quinquefolia',
        'toxicity': 'NONTOXIC'
    },
    '001': {
        'common_name': 'Boxelder',
        'scientific_name': 'Acer negundo',
        'toxicity': 'NONTOXIC'
    },
    '002': {
        'common_name': 'Jack_in_the_Pulpit',
        'scientific_name': 'Arisaema triphyllum',
        'toxicity': 'NONTOXIC'
    },
    '003': {
        'common_name': 'Bear_Oak',
        'scientific_name': 'Quercus ilicifolia',
        'toxicity': 'NONTOXIC'
    },
    '004': {
        'common_name': 'Fragrant_Sumac',
        'scientific_name': 'Rhus aromatica',
        'toxicity': 'NONTOXIC'
    }
}

# ============================================================
# REORGANIZATION FUNCTION
# ============================================================

def reorganize_dataset(base_dir, output_dir, toxic_species, nontoxic_species):
    """
    Reorganize dataset from nested to flat 10-class structure.
    
    Args:
        base_dir (str): Original dataset path
        output_dir (str): Output path for reorganized dataset
        toxic_species (dict): Toxic species metadata
        nontoxic_species (dict): Non-toxic species metadata
    
    Returns:
        dict: Statistics about reorganization
    """
    
    print("="*70)
    print("🔄 TOXIC PLANT DATASET REORGANIZATION")
    print("="*70)
    print(f"\n📂 Source: {base_dir}")
    print(f"📂 Destination: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    stats = {
        'total_images': 0,
        'species': {}
    }
    
    # Process TOXIC species
    print("\n" + "="*70)
    print("☠️  PROCESSING TOXIC SPECIES")
    print("="*70)
    
    toxic_dir = os.path.join(base_dir, "toxic_images")
    
    for folder_num, species_info in toxic_species.items():
        common_name = species_info['common_name']
        scientific_name = species_info['scientific_name']
        
        source = os.path.join(toxic_dir, folder_num)
        destination = os.path.join(output_dir, f"TOXIC_{common_name}")
        
        if not os.path.exists(source):
            print(f"\n⚠️  WARNING: Source not found: {source}")
            continue
        
        # Create destination folder
        os.makedirs(destination, exist_ok=True)
        
        # Copy all images
        images = [f for f in os.listdir(source) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img in images:
            src_path = os.path.join(source, img)
            dst_path = os.path.join(destination, img)
            shutil.copy2(src_path, dst_path)
        
        stats['species'][f"TOXIC_{common_name}"] = len(images)
        stats['total_images'] += len(images)
        
        print(f"\n✅ {common_name}")
        print(f"   Scientific: {scientific_name}")
        print(f"   Images: {len(images):,}")
        print(f"   Destination: TOXIC_{common_name}/")
    
    # Process NON-TOXIC species
    print("\n" + "="*70)
    print("🌿 PROCESSING NON-TOXIC SPECIES")
    print("="*70)
    
    nontoxic_dir = os.path.join(base_dir, "nontoxic_images")
    
    for folder_num, species_info in nontoxic_species.items():
        common_name = species_info['common_name']
        scientific_name = species_info['scientific_name']
        
        source = os.path.join(nontoxic_dir, folder_num)
        destination = os.path.join(output_dir, f"NONTOXIC_{common_name}")
        
        if not os.path.exists(source):
            print(f"\n⚠️  WARNING: Source not found: {source}")
            continue
        
        # Create destination folder
        os.makedirs(destination, exist_ok=True)
        
        # Copy all images
        images = [f for f in os.listdir(source) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for img in images:
            src_path = os.path.join(source, img)
            dst_path = os.path.join(destination, img)
            shutil.copy2(src_path, dst_path)
        
        stats['species'][f"NONTOXIC_{common_name}"] = len(images)
        stats['total_images'] += len(images)
        
        print(f"\n✅ {common_name}")
        print(f"   Scientific: {scientific_name}")
        print(f"   Images: {len(images):,}")
        print(f"   Destination: NONTOXIC_{common_name}/")
    
    return stats

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Run reorganization
    stats = reorganize_dataset(BASE_DIR, OUTPUT_DIR, TOXIC_SPECIES, NONTOXIC_SPECIES)
    
    # Print summary
    print("\n" + "="*70)
    print("✅ REORGANIZATION COMPLETE!")
    print("="*70)
    
    print(f"\n📊 Summary:")
    print(f"   Total images: {stats['total_images']:,}")
    print(f"   Total species: {len(stats['species'])}")
    
    print(f"\n📂 New structure: {OUTPUT_DIR}/")
    for species_name in sorted(stats['species'].keys()):
        count = stats['species'][species_name]
        emoji = "☠️ " if "TOXIC" in species_name else "🌿"
        print(f"   {emoji} {species_name}: {count:,} images")
    
    print("\n" + "="*70)
    print("🎯 NEXT STEPS")
    print("="*70)
    print(f"\n1. Update notebook BASE_DIR to:")
    print(f"   BASE_DIR = r\"{OUTPUT_DIR}\"")
    print(f"\n2. Run the complete 10-class notebook")
    print(f"\n3. Expected results:")
    print(f"   - 10 classes detected ✅")
    print(f"   - Species accuracy: 75-85%")
    print(f"   - Binary toxicity: 80-90%")
    
    print("\n" + "="*70)
    print("✅ Dataset ready for training!")
    print("="*70)
