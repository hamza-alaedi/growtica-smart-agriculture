"""
Plant Disease Detection - Model Testing & Inference
=====================================================
Use this script to test your trained model and make predictions

Usage:
    1. Test on validation set:
       python test_model.py --checkpoint ./plant_disease_model/best_model.pth --test-dir path/to/valid
    
    2. Predict single image:
       python test_model.py --checkpoint ./plant_disease_model/best_model.pth --image path/to/image.jpg
    
    3. Batch prediction on folder:
       python test_model.py --checkpoint ./plant_disease_model/best_model.pth --predict-dir path/to/images
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
from pathlib import Path


def get_model(model_name, num_classes):
    """Load model architecture"""
    if model_name == 'efficientnet_b4':
        model = models.efficientnet_b4(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(model.classifier[1].in_features, num_classes)
        )
    elif model_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier.in_features, num_classes)
        )
    return model


def get_transforms(image_size=224):
    """Get inference transforms"""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def load_checkpoint(checkpoint_path, device='cuda'):
    """Load trained model from checkpoint"""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model_name = checkpoint.get('model_name', 'efficientnet_b4')
    num_classes = checkpoint.get('num_classes', 38)
    class_names = checkpoint.get('class_names', [f'class_{i}' for i in range(num_classes)])
    
    model = get_model(model_name, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model: {model_name}")
    print(f"Classes: {num_classes}")
    print(f"Trained accuracy: {checkpoint.get('accuracy', 0)*100:.2f}%")
    
    return model, class_names


def predict_image(model, image_path, class_names, transform, device='cuda'):
    """Predict disease for a single image"""
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    # Top 5 predictions
    top5_probs, top5_indices = torch.topk(probs, min(5, len(class_names)))
    top5 = [(class_names[idx], prob.item()) for idx, prob in zip(top5_indices[0], top5_probs[0])]
    
    return {
        'class': class_names[predicted.item()],
        'confidence': confidence.item(),
        'top5': top5
    }


def test_dataset(model, test_dir, class_names, transform, device='cuda', batch_size=32):
    """Test model on a dataset directory"""
    print(f"\nTesting on: {test_dir}")
    
    dataset = ImageFolder(test_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Macro F1: {macro_f1*100:.2f}%")
    print(f"Weighted F1: {weighted_f1*100:.2f}%")
    
    # Classification report
    print("\nClassification Report:")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)
    
    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'report': report
    }


def predict_directory(model, predict_dir, class_names, transform, device='cuda'):
    """Predict all images in a directory"""
    print(f"\nPredicting images in: {predict_dir}")
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    images = [f for f in Path(predict_dir).iterdir() 
              if f.suffix.lower() in image_extensions]
    
    results = []
    for img_path in tqdm(images, desc='Predicting'):
        pred = predict_image(model, str(img_path), class_names, transform, device)
        results.append({
            'file': img_path.name,
            'predicted_class': pred['class'],
            'confidence': pred['confidence'],
            'top5': pred['top5']
        })
        
    return results


def plot_results(labels, predictions, class_names, output_dir='.'):
    """Generate and save visualization plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    sns.heatmap(cm, annot=False, cmap='Blues', ax=axes[0],
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title('Confusion Matrix (Counts)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.heatmap(cm_normalized, annot=False, cmap='Blues', ax=axes[1],
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].set_title('Confusion Matrix (Normalized)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Per-class accuracy bar chart
    class_acc = cm.diagonal() / cm.sum(axis=1)
    
    plt.figure(figsize=(20, 8))
    bars = plt.bar(range(len(class_names)), class_acc * 100)
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.xlabel('Class')
    plt.ylabel('Accuracy (%)')
    plt.title('Per-Class Accuracy')
    plt.axhline(y=np.mean(class_acc) * 100, color='r', linestyle='--', label=f'Mean: {np.mean(class_acc)*100:.1f}%')
    plt.legend()
    
    # Color bars based on performance
    for i, (bar, acc) in enumerate(zip(bars, class_acc)):
        if acc < 0.8:
            bar.set_color('red')
        elif acc < 0.9:
            bar.set_color('orange')
        else:
            bar.set_color('green')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_accuracy.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Test Plant Disease Detection Model')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--test-dir', help='Directory with test dataset (ImageFolder format)')
    parser.add_argument('--image', help='Single image to predict')
    parser.add_argument('--predict-dir', help='Directory of images to predict')
    parser.add_argument('--output-dir', default='./test_results', help='Output directory')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--batch-size', type=int, default=32)
    
    args = parser.parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # Load model
    model, class_names = load_checkpoint(args.checkpoint, args.device)
    transform = get_transforms()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Single image prediction
    if args.image:
        print(f"\n{'='*60}")
        print("SINGLE IMAGE PREDICTION")
        print('='*60)
        
        result = predict_image(model, args.image, class_names, transform, args.device)
        
        print(f"\nImage: {args.image}")
        print(f"Predicted Class: {result['class']}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print("\nTop 5 Predictions:")
        for cls, prob in result['top5']:
            print(f"  {cls}: {prob*100:.2f}%")
    
    # Test on dataset
    if args.test_dir:
        results = test_dataset(model, args.test_dir, class_names, transform, 
                              args.device, args.batch_size)
        
        # Generate plots
        plot_results(results['labels'], results['predictions'], 
                    class_names, args.output_dir)
        
        # Save results
        with open(os.path.join(args.output_dir, 'test_results.json'), 'w') as f:
            json.dump({
                'accuracy': float(results['accuracy']),
                'macro_f1': float(results['macro_f1']),
                'weighted_f1': float(results['weighted_f1'])
            }, f, indent=2)
        
        with open(os.path.join(args.output_dir, 'classification_report.txt'), 'w') as f:
            f.write(results['report'])
    
    # Batch prediction
    if args.predict_dir:
        results = predict_directory(model, args.predict_dir, class_names, 
                                   transform, args.device)
        
        # Print results
        print(f"\n{'='*60}")
        print("BATCH PREDICTIONS")
        print('='*60)
        for r in results:
            print(f"{r['file']}: {r['predicted_class']} ({r['confidence']*100:.1f}%)")
        
        # Save results
        with open(os.path.join(args.output_dir, 'batch_predictions.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {args.output_dir}/batch_predictions.json")


if __name__ == '__main__':
    main()
