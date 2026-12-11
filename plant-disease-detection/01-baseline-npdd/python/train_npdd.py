"""
Plant Disease Detection - Quick Start Training Script
======================================================
Ready-to-run version for NPDD (New Plant Diseases Dataset)

Usage:
    1. Update TRAIN_DIR and VALID_DIR paths below
    2. Run: python train_npdd.py
    
Expected Performance (based on literature):
    - EfficientNet-B4: 97-99%+ accuracy
    - ResNet50: 95-99% accuracy
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

# ============================================================================
# CONFIGURATION - UPDATE THESE PATHS!
# ============================================================================

# Update these paths to your dataset location
TRAIN_DIR = r"D:\Senior Ai cores\Plant Disease Detection\New Plant Diseases Dataset(Augmented)\train"
VALID_DIR = r"D:\Senior Ai cores\Plant Disease Detection\New Plant Diseases Dataset(Augmented)\valid"

# Model: 'efficientnet_b4', 'resnet50', 'densenet121'
MODEL_NAME = 'efficientnet_b4'

# Training settings
NUM_EPOCHS = 30
BATCH_SIZE = 32  # Reduce to 16 if GPU memory issues
LEARNING_RATE = 0.001
IMAGE_SIZE = 224

# Output directory
SAVE_DIR = './plant_disease_model'

# ============================================================================
# SETUP
# ============================================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================================
# DATA LOADING
# ============================================================================

# Training augmentations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Validation - no augmentation
valid_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print("\nLoading datasets...")
train_dataset = ImageFolder(TRAIN_DIR, transform=train_transform)
valid_dataset = ImageFolder(VALID_DIR, transform=valid_transform)

NUM_CLASSES = len(train_dataset.classes)
class_names = train_dataset.classes

print(f"Number of classes: {NUM_CLASSES}")
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(valid_dataset)}")

# Data loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=4, pin_memory=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                          num_workers=4, pin_memory=True)

# ============================================================================
# MODEL
# ============================================================================

print(f"\nLoading {MODEL_NAME} model...")

if MODEL_NAME == 'efficientnet_b4':
    model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    )
elif MODEL_NAME == 'resnet50':
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, NUM_CLASSES)
    )
elif MODEL_NAME == 'densenet121':
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.classifier.in_features, NUM_CLASSES)
    )

model = model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# ============================================================================
# TRAINING SETUP
# ============================================================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, epochs=NUM_EPOCHS, 
    steps_per_epoch=len(train_loader)
)

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({'loss': f'{running_loss/total:.4f}', 'acc': f'{100*correct/total:.2f}%'})
    
    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Validating'):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return running_loss / len(loader.dataset), accuracy, all_preds, all_labels

# ============================================================================
# TRAINING LOOP
# ============================================================================

print("\n" + "="*60)
print("STARTING TRAINING")
print("="*60)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                         optimizer, scheduler, device)
    val_loss, val_acc, val_preds, val_labels = validate(model, valid_loader, 
                                                         criterion, device)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
    
    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'accuracy': val_acc,
            'class_names': class_names,
            'model_name': MODEL_NAME,
            'num_classes': NUM_CLASSES
        }, os.path.join(SAVE_DIR, 'best_model.pth'))
        print(f"✓ Best model saved! Accuracy: {val_acc*100:.2f}%")

# ============================================================================
# EVALUATION
# ============================================================================

print("\n" + "="*60)
print("TRAINING COMPLETE - GENERATING EVALUATION")
print("="*60)

# Load best model
checkpoint = torch.load(os.path.join(SAVE_DIR, 'best_model.pth'))
model.load_state_dict(checkpoint['model_state_dict'])

# Final evaluation
val_loss, val_acc, all_preds, all_labels = validate(model, valid_loader, criterion, device)

# Classification report
print("\nClassification Report:")
report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
print(report)

# Save report
with open(os.path.join(SAVE_DIR, 'classification_report.txt'), 'w') as f:
    f.write(f"Model: {MODEL_NAME}\n")
    f.write(f"Best Accuracy: {best_acc*100:.2f}%\n\n")
    f.write(report)

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['val_loss'], label='Validation')
axes[0].set_title('Loss')
axes[0].legend()
axes[1].plot(history['train_acc'], label='Train')
axes[1].plot(history['val_acc'], label='Validation')
axes[1].set_title('Accuracy')
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'training_history.png'), dpi=150)
plt.close()

# Plot confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(20, 16))
sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix.png'), dpi=150)
plt.close()

# Save results
results = {
    'model': MODEL_NAME,
    'best_accuracy': float(best_acc),
    'final_accuracy': float(val_acc),
    'macro_f1': float(f1_score(all_labels, all_preds, average='macro')),
    'weighted_f1': float(f1_score(all_labels, all_preds, average='weighted')),
    'num_classes': NUM_CLASSES,
    'class_names': class_names
}

with open(os.path.join(SAVE_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print(f"Model: {MODEL_NAME}")
print(f"Best Validation Accuracy: {best_acc*100:.2f}%")
print(f"Macro F1-Score: {results['macro_f1']*100:.2f}%")
print(f"Weighted F1-Score: {results['weighted_f1']*100:.2f}%")
print(f"\nAll outputs saved to: {SAVE_DIR}")
