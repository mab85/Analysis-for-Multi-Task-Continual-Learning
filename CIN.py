import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, mobilenet_v2, densenet121
import numpy as np
import os
import gc
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
import time
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report
warnings.filterwarnings('ignore')

# Set plotting style with larger fonts for better visibility
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12

# ============================ DATASET CLASSES ============================
class CIFAR10Dataset(Dataset):
    def __init__(self, root='./data', train=True, transform=None, sample_fraction=1.0):
        self.transform = transform
        self.dataset = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        self.data = self.dataset.data
        self.targets = self.dataset.targets
        
        if sample_fraction < 1.0:
            num_samples = int(len(self.data) * sample_fraction)
            indices = np.random.choice(len(self.data), num_samples, replace=False)
            self.data = self.data[indices]
            self.targets = np.array(self.targets)[indices]
        else:
            self.targets = np.array(self.targets)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img = self.data[idx]
        img = transforms.ToPILImage()(img)
        label = self.targets[idx]
        
        if self.transform:
            img = self.transform(img)
        
        return img, torch.tensor(label, dtype=torch.long)

class CIFAR100Dataset(Dataset):
    def __init__(self, root='./data', train=True, transform=None, sample_fraction=1.0):
        self.transform = transform
        self.dataset = torchvision.datasets.CIFAR100(root=root, train=train, download=True)
        self.data = self.dataset.data
        self.targets = self.dataset.targets
        
        if sample_fraction < 1.0:
            num_samples = int(len(self.data) * sample_fraction)
            indices = np.random.choice(len(self.data), num_samples, replace=False)
            self.data = self.data[indices]
            self.targets = np.array(self.targets)[indices]
        else:
            self.targets = np.array(self.targets)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img = self.data[idx]
        img = transforms.ToPILImage()(img)
        label = self.targets[idx]
        
        if self.transform:
            img = self.transform(img)
        
        return img, torch.tensor(label, dtype=torch.long)

# ============================ MODEL ARCHITECTURES ============================
class ResidualBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out

# 1. CIN (Columnar Independent Network) - Previously called PNN
class IndependentColumn(nn.Module):
    def __init__(self, num_classes=10):
        super(IndependentColumn, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.4),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.5),
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class ColumnarIndependentNetwork(nn.Module):
    def __init__(self, num_classes_per_task):
        super(ColumnarIndependentNetwork, self).__init__()
        self.num_tasks = len(num_classes_per_task)
        self.columns = nn.ModuleList()
        for num_classes in num_classes_per_task:
            self.columns.append(IndependentColumn(num_classes))
    
    def forward(self, x, task_idx):
        return self.columns[task_idx](x)

# 2. AutoEncoderClassifier (Combines reconstruction and classification)
class AutoEncoderClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(AutoEncoderClassifier, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        self.reconstruction_weight = 0.5
    
    def forward(self, x, return_recon=False):
        encoded = self.encoder(x)
        
        if return_recon:
            reconstructed = self.decoder(encoded)
            classified = self.classifier(encoded)
            return classified, reconstructed
        else:
            classified = self.classifier(encoded)
            return classified

# 3. BasicConvNet (Simple convolutional baseline)
class BasicConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super(BasicConvNet, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ============================ ADAPTED STANDARD MODELS ============================
def get_resnet(num_classes=10):
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_mobilenet(num_classes=10):
    model = mobilenet_v2(pretrained=False)
    model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def get_densenet(num_classes=10):
    model = densenet121(pretrained=False)
    model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model

# ============================ TRAINING UTILITIES ============================
class TrainingMetrics:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.epoch_times = []
        self.confusion_matrices = {}
    
    def update(self, train_loss, val_loss, train_acc, val_acc, epoch_time):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accs.append(train_acc)
        self.val_accs.append(val_acc)
        self.epoch_times.append(epoch_time)
    
    def get_summary(self):
        return {
            'final_train_loss': self.train_losses[-1] if self.train_losses else 0,
            'final_val_loss': self.val_losses[-1] if self.val_losses else 0,
            'final_train_acc': self.train_accs[-1] if self.train_accs else 0,
            'final_val_acc': self.val_accs[-1] if self.val_accs else 0,
            'best_val_acc': max(self.val_accs) if self.val_accs else 0,
            'avg_epoch_time': np.mean(self.epoch_times) if self.epoch_times else 0,
            'total_params': 0
        }

# ============================ CONFUSION MATRIX UTILITIES ============================
def plot_confusion_matrix(cm, classes, model_name, task_name, results_dir, normalize=False):
    """
    Plot confusion matrix
    """
    plt.figure(figsize=(12, 10))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        title = f'Normalized Confusion Matrix - {model_name} - {task_name}'
    else:
        title = f'Confusion Matrix - {model_name} - {task_name}'
    
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    
    # For large number of classes (like CIFAR-100), show fewer ticks
    if len(classes) > 20:
        step = max(1, len(classes) // 20)
        plt.xticks(tick_marks[::step], classes[::step], rotation=45, ha='right')
        plt.yticks(tick_marks[::step], classes[::step])
    else:
        plt.xticks(tick_marks, classes, rotation=45, ha='right')
        plt.yticks(tick_marks, classes)
    
    # Add text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:  # Only show non-zero values
                plt.text(j, i, format(cm[i, j], fmt),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=8)
    
    plt.ylabel('True label', fontsize=14)
    plt.xlabel('Predicted label', fontsize=14)
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(results_dir, 'visualizations', 'confusion_matrices')
    os.makedirs(save_path, exist_ok=True)
    
    filename = f'confusion_matrix_{model_name}_{task_name}'
    if normalize:
        filename += '_normalized'
    
    plt.savefig(os.path.join(save_path, f'{filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_path, f'{filename}.pdf'))
    plt.close()
    
    # Also save as text file
    np.savetxt(os.path.join(save_path, f'{filename}.txt'), cm, fmt='%d')

def compute_confusion_matrix(model, dataloader, device, task_idx=0, is_cin=False):
    """
    Compute confusion matrix for a model
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc='Computing confusion matrix', leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            
            if is_cin:
                outputs = model(inputs, task_idx)
            elif isinstance(model, AutoEncoderClassifier):
                outputs = model(inputs, return_recon=False)
            else:
                outputs = model(inputs)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds)

# ============================ TRAINING FUNCTION ============================
def train_model(model, train_loader, val_loader, device='cuda', 
                num_epochs=50, model_name='model', task_idx=0, 
                is_cin=False, learning_rate=0.001, compute_cm=True):
    """Train a model and return metrics"""
    
    model.to(device)
    metrics = TrainingMetrics()
    
    # Different optimizers for different models
    if 'resnet' in model_name.lower() or 'densenet' in model_name.lower():
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif 'mobilenet' in model_name.lower():
        optimizer = optim.RMSprop(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif 'autoencoder' in model_name.lower():
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Loss functions
    criterion_class = nn.CrossEntropyLoss()
    criterion_recon = nn.MSELoss() if 'autoencoder' in model_name.lower() else None
    
    best_val_acc = 0.0
    best_model_state = None
    
    print(f"\nTraining {model_name}...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass based on model type
            if isinstance(model, AutoEncoderClassifier):
                outputs, reconstructions = model(inputs, return_recon=True)
                loss_class = criterion_class(outputs, targets)
                loss_recon = criterion_recon(reconstructions, inputs)
                loss = loss_class + model.reconstruction_weight * loss_recon
            elif is_cin:
                outputs = model(inputs, task_idx)
                loss = criterion_class(outputs, targets)
            else:
                outputs = model(inputs)
                loss = criterion_class(outputs, targets)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                if isinstance(model, AutoEncoderClassifier):
                    outputs = model(inputs, return_recon=False)
                elif is_cin:
                    outputs = model(inputs, task_idx)
                else:
                    outputs = model(inputs)
                
                loss = criterion_class(outputs, targets)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        # Calculate metrics
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        train_loss = train_loss / len(train_loader)
        val_loss = val_loss / len(val_loader)
        epoch_time = time.time() - start_time
        
        # Update scheduler
        if isinstance(model, AutoEncoderClassifier):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # Update metrics
        metrics.update(train_loss, val_loss, train_acc, val_acc, epoch_time)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    summary = metrics.get_summary()
    summary['total_params'] = total_params
    
    return model, metrics, summary

# ============================ EXPERIMENT RUNNER ============================
class ExperimentRunner:
    def __init__(self, root='./data', results_dir='./experiment_results'):
        self.root = root
        self.results_dir = results_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'trained_models'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'visualizations'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'performance_metrics'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'visualizations', 'confusion_matrices'), exist_ok=True)
        os.makedirs(os.path.join(results_dir, 'visualizations', 'dataset_analysis'), exist_ok=True)
        
        # Experiment results storage
        self.results = {}
        self.metrics = {}
        self.dataset_size_results = {}
    
    def get_transforms(self, train=True):
        """Get data transforms"""
        if train:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        return transform
    
    def run_progressive_experiment(self, datasets=['cifar10', 'cifar100'], 
                                   sample_fraction=1.0, batch_size=128, 
                                   num_epochs=50):
        """Run progressive learning experiment with all models"""
        
        all_results = {}
        
        # Define models to test with new names
        models_config = {
            'CIN': {
                'constructor': lambda: ColumnarIndependentNetwork([10, 100]),
                'is_cin': True,
                'learning_rate': 0.001
            },
            'AutoEncoderClassifier': {
                'constructor': lambda: AutoEncoderClassifier(10),
                'is_cin': False,
                'learning_rate': 0.001
            },
            'BasicConvNet': {
                'constructor': lambda: BasicConvNet(10),
                'is_cin': False,
                'learning_rate': 0.001
            },
            'ResNet18': {
                'constructor': lambda: get_resnet(10),
                'is_cin': False,
                'learning_rate': 0.1
            },
            'MobileNetV2': {
                'constructor': lambda: get_mobilenet(10),
                'is_cin': False,
                'learning_rate': 0.01
            },
            'DenseNet121': {
                'constructor': lambda: get_densenet(10),
                'is_cin': False,
                'learning_rate': 0.1
            }
        }
        
        # Train each model progressively
        for model_name, config in models_config.items():
            print(f"\n{'='*80}")
            print(f"Training {model_name} progressively on {datasets}")
            print('='*80)
            
            model_results = {}
            model_metrics = {}
            
            # Initialize model
            model = config['constructor']()
            is_cin = config['is_cin']
            
            for task_idx, dataset_name in enumerate(datasets):
                print(f"\nTask {task_idx+1}: {dataset_name.upper()}")
                
                # Get dataloaders
                transform = self.get_transforms(train=True)
                if dataset_name == 'cifar10':
                    DatasetClass = CIFAR10Dataset
                    num_classes = 10
                    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                                 'dog', 'frog', 'horse', 'ship', 'truck']
                else:
                    DatasetClass = CIFAR100Dataset
                    num_classes = 100
                    class_names = list(range(100))
                
                # Update model for current task if needed
                if not is_cin and task_idx > 0:
                    model = config['constructor']()
                    if dataset_name == 'cifar100':
                        if model_name == 'ResNet18':
                            model = get_resnet(100)
                        elif model_name == 'MobileNetV2':
                            model = get_mobilenet(100)
                        elif model_name == 'DenseNet121':
                            model = get_densenet(100)
                        elif model_name == 'AutoEncoderClassifier':
                            model = AutoEncoderClassifier(100)
                        elif model_name == 'BasicConvNet':
                            model = BasicConvNet(100)
                
                train_dataset = DatasetClass(
                    root=self.root, train=True, 
                    transform=transform, sample_fraction=sample_fraction
                )
                val_dataset = DatasetClass(
                    root=self.root, train=False, 
                    transform=self.get_transforms(train=False), 
                    sample_fraction=min(0.2, sample_fraction)
                )
                
                train_loader = DataLoader(
                    train_dataset, batch_size=batch_size, 
                    shuffle=True, num_workers=2
                )
                val_loader = DataLoader(
                    val_dataset, batch_size=batch_size*2, 
                    shuffle=False, num_workers=2
                )
                
                # Train model
                trained_model, metrics, summary = train_model(
                    model, train_loader, val_loader, 
                    device=self.device, num_epochs=num_epochs,
                    model_name=model_name, task_idx=task_idx,
                    is_cin=is_cin, learning_rate=config['learning_rate']
                )
                
                # Store results
                task_key = f'task_{task_idx+1}_{dataset_name}'
                model_results[task_key] = summary
                model_metrics[task_key] = {
                    'train_losses': metrics.train_losses,
                    'val_losses': metrics.val_losses,
                    'train_accs': metrics.train_accs,
                    'val_accs': metrics.val_accs,
                    'epoch_times': metrics.epoch_times
                }
                
                # Save model
                model_path = os.path.join(
                    self.results_dir, 'trained_models', 
                    f'{model_name}_{dataset_name}.pth'
                )
                torch.save(trained_model.state_dict(), model_path)
                
                # Compute and plot confusion matrix
                print(f"Computing confusion matrix for {model_name} on {dataset_name}...")
                true_labels, pred_labels = compute_confusion_matrix(
                    trained_model, val_loader, self.device, task_idx, is_cin
                )
                
                cm = confusion_matrix(true_labels, pred_labels)
                
                # Plot confusion matrix
                plot_confusion_matrix(
                    cm, class_names, model_name, dataset_name, self.results_dir
                )
                
                # Also plot normalized confusion matrix
                plot_confusion_matrix(
                    cm, class_names, model_name, dataset_name, self.results_dir, normalize=True
                )
                
                # Save confusion matrix data
                np.save(os.path.join(self.results_dir, 'performance_metrics', f'{model_name}_{dataset_name}_cm.npy'), cm)
                
                # Print classification report
                print(f"\nClassification Report for {model_name} on {dataset_name}:")
                if dataset_name == 'cifar10':
                    target_names = class_names
                else:
                    target_names = [str(i) for i in range(100)]
                
                report = classification_report(true_labels, pred_labels, 
                                             target_names=target_names[:num_classes],
                                             digits=3)
                print(report)
                
                # Save classification report
                with open(os.path.join(self.results_dir, 'performance_metrics', 
                                     f'{model_name}_{dataset_name}_classification_report.txt'), 'w') as f:
                    f.write(report)
            
            # Store overall results
            all_results[model_name] = model_results
            self.metrics[model_name] = model_metrics
        
        self.results = all_results
        self.save_results()
        self.plot_comparisons()
        
        return all_results
    
    def run_dataset_size_experiment(self, dataset='cifar10', 
                                    sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
                                    batch_size=128, num_epochs=30):
        """
        Run experiment with different dataset sizes
        """
        print(f"\n{'='*80}")
        print(f"Dataset Size Experiment on {dataset.upper()}")
        print('='*80)
        
        # Define models to test
        models_config = {
            'CIN': {
                'constructor': lambda size: ColumnarIndependentNetwork([10]) if dataset == 'cifar10' else ColumnarIndependentNetwork([100]),
                'is_cin': True,
                'learning_rate': 0.001
            },
            'ResNet18': {
                'constructor': lambda size: get_resnet(10 if dataset == 'cifar10' else 100),
                'is_cin': False,
                'learning_rate': 0.1
            },
            'MobileNetV2': {
                'constructor': lambda size: get_mobilenet(10 if dataset == 'cifar10' else 100),
                'is_cin': False,
                'learning_rate': 0.01
            }
        }
        
        size_results = {}
        
        for size in sizes:
            print(f"\nTraining with {size*100}% of {dataset} dataset")
            print("-" * 40)
            
            size_key = f"size_{int(size*100)}"
            size_results[size_key] = {}
            
            # Get dataloaders for current size
            transform = self.get_transforms(train=True)
            if dataset == 'cifar10':
                DatasetClass = CIFAR10Dataset
                num_classes = 10
            else:
                DatasetClass = CIFAR100Dataset
                num_classes = 100
            
            train_dataset = DatasetClass(
                root=self.root, train=True, 
                transform=transform, sample_fraction=size
            )
            val_dataset = DatasetClass(
                root=self.root, train=False, 
                transform=self.get_transforms(train=False), 
                sample_fraction=min(0.2, size)
            )
            
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, 
                shuffle=True, num_workers=2
            )
            val_loader = DataLoader(
                val_dataset, batch_size=batch_size*2, 
                shuffle=False, num_workers=2
            )
            
            # Train each model
            for model_name, config in models_config.items():
                print(f"\nTraining {model_name}...")
                
                model = config['constructor'](size)
                is_cin = config['is_cin']
                
                trained_model, metrics, summary = train_model(
                    model, train_loader, val_loader,
                    device=self.device, num_epochs=num_epochs,
                    model_name=model_name, task_idx=0,
                    is_cin=is_cin, learning_rate=config['learning_rate']
                )
                
                size_results[size_key][model_name] = summary
            
            # Clean up to save memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        self.dataset_size_results[dataset] = size_results
        self.plot_dataset_size_analysis(dataset)
        
        return size_results
    
    def plot_dataset_size_analysis(self, dataset):
        """
        Plot analysis of dataset size experiments
        """
        if dataset not in self.dataset_size_results:
            return
        
        size_data = self.dataset_size_results[dataset]
        
        # Extract sizes and accuracies
        sizes = []
        model_accuracies = defaultdict(list)
        model_times = defaultdict(list)
        
        for size_key, models_data in size_data.items():
            size = float(size_key.split('_')[1]) / 100
            sizes.append(size)
            
            for model_name, metrics in models_data.items():
                model_accuracies[model_name].append(metrics['best_val_acc'])
                model_times[model_name].append(metrics['avg_epoch_time'])
        
        # Create figure with subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Accuracy vs Dataset Size
        ax1 = axes[0]
        for model_name, accuracies in model_accuracies.items():
            ax1.plot(sizes, accuracies, 'o-', linewidth=2, markersize=8, label=model_name)
        
        ax1.set_xlabel('Dataset Size Fraction', fontsize=14)
        ax1.set_ylabel('Validation Accuracy (%)', fontsize=14)
        ax1.set_title(f'Accuracy vs Dataset Size on {dataset.upper()}', fontsize=16, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=12)
        ax1.set_xlim(0, 1.05)
        
        # Add value labels
        for model_name, accuracies in model_accuracies.items():
            for x, y in zip(sizes, accuracies):
                ax1.text(x, y + 0.5, f'{y:.1f}', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Training Time vs Dataset Size
        ax2 = axes[1]
        for model_name, times in model_times.items():
            ax2.plot(sizes, times, 's-', linewidth=2, markersize=8, label=model_name)
        
        ax2.set_xlabel('Dataset Size Fraction', fontsize=14)
        ax2.set_ylabel('Average Epoch Time (seconds)', fontsize=14)
        ax2.set_title(f'Training Time vs Dataset Size on {dataset.upper()}', fontsize=16, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=12)
        ax2.set_xlim(0, 1.05)
        
        # Add value labels
        for model_name, times in model_times.items():
            for x, y in zip(sizes, times):
                ax2.text(x, y + 0.5, f'{y:.1f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        # Save figure
        save_dir = os.path.join(self.results_dir, 'visualizations', 'dataset_analysis')
        os.makedirs(save_dir, exist_ok=True)
        
        plt.savefig(os.path.join(save_dir, f'dataset_size_analysis_{dataset}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, f'dataset_size_analysis_{dataset}.pdf'))
        plt.close()
        
        # Create efficiency plot (Accuracy per unit time)
        plt.figure(figsize=(10, 8))
        
        for model_name in model_accuracies.keys():
            efficiencies = []
            for i, size in enumerate(sizes):
                if i < len(model_accuracies[model_name]) and i < len(model_times[model_name]):
                    if model_times[model_name][i] > 0:
                        efficiency = model_accuracies[model_name][i] / model_times[model_name][i]
                        efficiencies.append(efficiency)
                    else:
                        efficiencies.append(0)
            
            plt.plot(sizes, efficiencies, '^-', linewidth=2, markersize=8, label=model_name)
        
        plt.xlabel('Dataset Size Fraction', fontsize=14)
        plt.ylabel('Accuracy per Second (Efficiency)', fontsize=14)
        plt.title(f'Model Efficiency vs Dataset Size on {dataset.upper()}', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=12)
        plt.xlim(0, 1.05)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'efficiency_vs_size_{dataset}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nDataset size analysis plots saved to: {save_dir}")
    
    def plot_training_time(self):
        """Plot training time comparison - IMPROVED VERSION"""
        plt.figure(figsize=(14, 10))
        
        # Extract training times
        model_names = []
        avg_epoch_times = []
        total_training_times = []
        
        for model_name in self.results:
            if 'task_1_cifar10' in self.results[model_name]:
                model_names.append(model_name)
                avg_time = self.results[model_name]['task_1_cifar10']['avg_epoch_time']
                total_time = avg_time * 50  # Assuming 50 epochs
                
                avg_epoch_times.append(avg_time)
                total_training_times.append(total_time)
        
        if not model_names:
            print("No training time data available")
            return
        
        # Create bar chart with better visualization
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        # Plot 1: Average Epoch Time
        bars1 = ax1.bar(x, avg_epoch_times, width, color='skyblue', edgecolor='black', linewidth=1.5)
        ax1.set_xlabel('Models', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Average Epoch Time (seconds)', fontsize=14, fontweight='bold')
        ax1.set_title('Average Training Time per Epoch', fontsize=16, fontweight='bold', pad=20)
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(avg_epoch_times)*0.01,
                    f'{height:.2f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Plot 2: Total Training Time
        bars2 = ax2.bar(x, total_training_times, width, color='lightcoral', edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Models', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Total Training Time (seconds)', fontsize=14, fontweight='bold')
        ax2.set_title('Total Training Time (50 epochs)', fontsize=16, fontweight='bold', pad=20)
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + max(total_training_times)*0.01,
                    f'{height:.0f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.suptitle('Training Time Comparison Analysis', fontsize=18, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save figure
        save_path = os.path.join(self.results_dir, 'visualizations', 'training_time_comparison_improved.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'training_time_comparison_improved.pdf'))
        plt.close()
        
        print(f"\nTraining time plot saved to: {save_path}")
        
        # Also create a combined plot
        self.plot_training_time_combined()
    
    def plot_training_time_combined(self):
        """Create a combined training time plot"""
        plt.figure(figsize=(16, 8))
        
        # Extract data
        model_names = []
        avg_epoch_times = []
        total_training_times = []
        
        for model_name in self.results:
            if 'task_1_cifar10' in self.results[model_name]:
                model_names.append(model_name)
                avg_time = self.results[model_name]['task_1_cifar10']['avg_epoch_time']
                total_time = avg_time * 50
                avg_epoch_times.append(avg_time)
                total_training_times.append(total_time)
        
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Plot both metrics
        bars1 = ax.bar(x - width/2, avg_epoch_times, width, label='Avg Epoch Time (s)', 
                      color='skyblue', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, total_training_times, width, label='Total Training Time (s)', 
                      color='salmon', alpha=0.8, edgecolor='black')
        
        ax.set_xlabel('Models', fontsize=14, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=14, fontweight='bold')
        ax.set_title('Training Time Analysis: Epoch vs Total Time', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(total_training_times)*0.005,
                       f'{height:.0f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'training_time_combined.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_comparisons(self):
        """Create comprehensive comparison plots"""
        
        # 1. Accuracy comparison bar chart
        self.plot_accuracy_comparison()
        
        # 2. Training curves comparison
        self.plot_training_curves()
        
        # 3. Model complexity vs accuracy
        self.plot_complexity_accuracy()
        
        # 4. Training time comparison (IMPROVED)
        self.plot_training_time()
        
        # 5. Progressive learning analysis
        self.plot_progressive_analysis()
        
        # 6. Multi-task learning comparison
        self.plot_multi_task_comparison()
        
        # 7. Confusion matrix summary
        self.plot_confusion_matrix_summary()
    
    def plot_accuracy_comparison(self):
        """Create bar chart comparing model accuracies"""
        
        if not self.results:
            print("No results to plot")
            return
            
        plt.figure(figsize=(14, 8))
        
        # Prepare data
        models = list(self.results.keys())
        tasks = ['CIFAR-10', 'CIFAR-100']
        
        # Extract accuracies
        accuracies = []
        for model_name in models:
            model_accs = []
            for task_idx, task in enumerate(tasks):
                task_key = f'task_{task_idx+1}_cifar{10 if task_idx==0 else 100}'
                if task_key in self.results[model_name]:
                    model_accs.append(self.results[model_name][task_key]['best_val_acc'])
                else:
                    model_accs.append(0)
            accuracies.append(model_accs)
        
        # Create bar chart
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for i, task in enumerate(tasks):
            task_accs = [acc[i] for acc in accuracies]
            ax.bar(x + (i-0.5)*width, task_accs, width, label=task)
        
        ax.set_xlabel('Models', fontsize=14)
        ax.set_ylabel('Validation Accuracy (%)', fontsize=14)
        ax.set_title('Model Performance Comparison on CIFAR Datasets', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for i, model_accs in enumerate(accuracies):
            for j, acc in enumerate(model_accs):
                ax.text(i + (j-0.5)*width, acc + 0.5, f'{acc:.1f}', 
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'accuracy_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'accuracy_comparison.pdf'))
        plt.close()
    
    def plot_training_curves(self):
        """Plot training and validation curves for all models"""
        
        if not self.metrics:
            print("No metrics to plot")
            return
            
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        model_names = list(self.metrics.keys())[:6]  # Plot first 6 models
        
        for idx, model_name in enumerate(model_names):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            
            # Get metrics for CIFAR-10
            task_key = 'task_1_cifar10'
            if task_key in self.metrics[model_name]:
                metrics = self.metrics[model_name][task_key]
                
                epochs = range(1, len(metrics['train_accs']) + 1)
                
                ax.plot(epochs, metrics['train_accs'], label='Train Acc', linewidth=2)
                ax.plot(epochs, metrics['val_accs'], label='Val Acc', linewidth=2)
                ax.plot(epochs, metrics['train_losses'], label='Train Loss', linestyle='--', alpha=0.7)
                ax.plot(epochs, metrics['val_losses'], label='Val Loss', linestyle='--', alpha=0.7)
                
                ax.set_title(f'{model_name}', fontsize=14, fontweight='bold')
                ax.set_xlabel('Epoch', fontsize=12)
                ax.set_ylabel('Accuracy / Loss', fontsize=12)
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
            
            if 'epochs' in locals():
                ax.set_xlim(1, max(epochs))
        
        plt.suptitle('Training Curves Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'training_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_complexity_accuracy(self):
        """Plot model complexity vs accuracy"""
        
        if not self.results:
            print("No results to plot")
            return
            
        plt.figure(figsize=(12, 8))
        
        # Extract parameters and accuracies
        complexities = []
        accuracies_cifar10 = []
        accuracies_cifar100 = []
        model_names = []
        
        for model_name in self.results:
            if 'task_1_cifar10' in self.results[model_name]:
                complexity = self.results[model_name]['task_1_cifar10']['total_params']
                accuracy_c10 = self.results[model_name]['task_1_cifar10']['best_val_acc']
                accuracy_c100 = self.results[model_name]['task_2_cifar100']['best_val_acc'] \
                    if 'task_2_cifar100' in self.results[model_name] else 0
                
                complexities.append(complexity / 1e6)  # Convert to millions
                accuracies_cifar10.append(accuracy_c10)
                accuracies_cifar100.append(accuracy_c100)
                model_names.append(model_name)
        
        # Create scatter plot
        plt.scatter(complexities, accuracies_cifar10, s=150, alpha=0.6, 
                   label='CIFAR-10', marker='o')
        plt.scatter(complexities, accuracies_cifar100, s=150, alpha=0.6, 
                   label='CIFAR-100', marker='s')
        
        # Add model labels
        for i, (x, y, name) in enumerate(zip(complexities, accuracies_cifar10, model_names)):
            plt.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points', 
                        fontsize=10, alpha=0.8)
        
        plt.xlabel('Model Complexity (Millions of Parameters)', fontsize=14)
        plt.ylabel('Accuracy (%)', fontsize=14)
        plt.title('Model Complexity vs Accuracy', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'complexity_vs_accuracy.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_progressive_analysis(self):
        """Analyze progressive learning performance"""
        
        if 'CIN' not in self.results:
            return
        
        plt.figure(figsize=(14, 10))
        
        # Compare CIN with other models on progressive learning
        models_to_compare = ['CIN', 'ResNet18', 'MobileNetV2', 'DenseNet121']
        
        # Extract task-wise accuracies
        task1_acc = []
        task2_acc = []
        
        for model_name in models_to_compare:
            if model_name in self.results:
                if 'task_1_cifar10' in self.results[model_name]:
                    task1_acc.append(self.results[model_name]['task_1_cifar10']['best_val_acc'])
                else:
                    task1_acc.append(0)
                
                if 'task_2_cifar100' in self.results[model_name]:
                    task2_acc.append(self.results[model_name]['task_2_cifar100']['best_val_acc'])
                else:
                    task2_acc.append(0)
        
        # Create grouped bar chart
        x = np.arange(len(models_to_compare))
        width = 0.35
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        # Task 1 accuracy
        bars1 = ax1.bar(x, task1_acc, width, label='CIFAR-10', color='lightblue')
        ax1.set_ylabel('Accuracy (%)', fontsize=14)
        ax1.set_title('Task 1 Performance (CIFAR-10)', fontsize=15, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models_to_compare, fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=11)
        
        # Task 2 accuracy
        bars2 = ax2.bar(x, task2_acc, width, label='CIFAR-100', color='lightcoral')
        ax2.set_ylabel('Accuracy (%)', fontsize=14)
        ax2.set_title('Task 2 Performance (CIFAR-100) - After Progressive Learning', 
                     fontsize=15, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(models_to_compare, fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=11)
        
        plt.suptitle('Progressive Learning Performance Analysis', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'progressive_analysis.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_multi_task_comparison(self):
        """Compare multi-task learning approaches"""
        
        if len(self.results) < 2:
            return
        
        # Focus on models that support multi-task learning
        multi_task_models = ['CIN', 'AutoEncoderClassifier', 'BasicConvNet']
        available_models = [m for m in multi_task_models if m in self.results]
        
        if len(available_models) < 2:
            return
        
        plt.figure(figsize=(12, 8))
        
        # Extract metrics for comparison
        comparison_data = []
        
        for model_name in available_models:
            if 'task_2_cifar100' in self.results[model_name]:
                data = self.results[model_name]['task_2_cifar100']
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': data['best_val_acc'],
                    'Train Loss': data['final_train_loss'],
                    'Val Loss': data['final_val_loss'],
                    'Params (M)': data['total_params'] / 1e6
                })
        
        # Convert to DataFrame for easy plotting
        df = pd.DataFrame(comparison_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Accuracy comparison
        ax1 = axes[0, 0]
        bars1 = ax1.bar(df['Model'], df['Accuracy'], color='lightgreen')
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Multi-Task Model Accuracy', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=11)
        
        # 2. Loss comparison
        ax2 = axes[0, 1]
        x = np.arange(len(df))
        width = 0.35
        bars2a = ax2.bar(x - width/2, df['Train Loss'], width, label='Train Loss', color='skyblue')
        bars2b = ax2.bar(x + width/2, df['Val Loss'], width, label='Val Loss', color='salmon')
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title('Training vs Validation Loss', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(df['Model'], fontsize=11)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Parameter efficiency
        ax3 = axes[1, 0]
        bars3 = ax3.bar(df['Model'], df['Params (M)'], color='gold')
        ax3.set_ylabel('Parameters (Millions)', fontsize=12)
        ax3.set_title('Model Size Comparison', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.2f}M', ha='center', va='bottom', fontsize=11)
        
        # 4. Radar chart for multi-dimensional comparison
        ax4 = axes[1, 1]
        
        # Normalize metrics for radar chart
        metrics_to_plot = ['Accuracy', 'Params (M)']
        normalized_data = []
        
        for _, row in df.iterrows():
            normalized = []
            for metric in metrics_to_plot:
                if metric == 'Params (M)':
                    # Lower is better for parameters
                    normalized.append(1 - (row[metric] / df[metric].max()))
                else:
                    normalized.append(row[metric] / df[metric].max())
            normalized_data.append(normalized)
        
        # Plot radar chart
        angles = np.linspace(0, 2*np.pi, len(metrics_to_plot), endpoint=False).tolist()
        angles += angles[:1]
        
        for idx, (model_name, values) in enumerate(zip(df['Model'], normalized_data)):
            values += values[:1]
            ax4.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax4.fill(angles, values, alpha=0.25)
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(['Accuracy', 'Efficiency\n(Lower params)'], fontsize=11)
        ax4.set_ylim(0, 1)
        ax4.set_title('Multi-Dimensional Comparison', fontsize=14, fontweight='bold')
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax4.grid(True)
        
        plt.suptitle('Multi-Task Learning Approaches Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'visualizations', 'multi_task_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrix_summary(self):
        """Create summary of confusion matrices"""
        plt.figure(figsize=(14, 10))
        
        models = list(self.results.keys())
        if not models:
            return
        
        # For each model, extract per-class accuracy from saved confusion matrices
        model_data = {}
        
        for model_name in models:
            # Try to load confusion matrices
            cm_files = []
            for task in ['cifar10', 'cifar100']:
                cm_file = os.path.join(self.results_dir, 'performance_metrics', f'{model_name}_{task}_cm.npy')
                if os.path.exists(cm_file):
                    cm = np.load(cm_file)
                    # Calculate per-class accuracy
                    per_class_acc = np.diag(cm) / cm.sum(axis=1) * 100
                    model_data[f'{model_name}_{task}'] = per_class_acc
        
        # Create a summary plot
        if model_data:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
            
            for idx, (name, accuracies) in enumerate(list(model_data.items())[:6]):
                if idx < len(axes):
                    ax = axes[idx]
                    ax.bar(range(len(accuracies)), accuracies, alpha=0.7, color='steelblue')
                    ax.set_xlabel('Class Index', fontsize=10)
                    ax.set_ylabel('Accuracy (%)', fontsize=10)
                    ax.set_title(f'Per-class Accuracy: {name}', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim(0, 100)
            
            plt.suptitle('Per-Class Accuracy Distribution', fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, 'visualizations', 'per_class_accuracy_summary.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def save_results(self):
        """Save experiment results to disk"""
        
        # Save numerical results
        results_file = os.path.join(self.results_dir, 'performance_metrics', 'experiment_results.json')
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=4)
        
        # Save dataset size results
        if self.dataset_size_results:
            size_file = os.path.join(self.results_dir, 'performance_metrics', 'dataset_size_results.json')
            with open(size_file, 'w') as f:
                json.dump(self.dataset_size_results, f, indent=4)
        
        print(f"Results saved to {results_file}")
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        
        report_path = os.path.join(self.results_dir, 'analysis_summary.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE ANALYSIS REPORT - PROGRESSIVE LEARNING EXPERIMENT\n")
            f.write("=" * 80 + "\n\n")
            
            # Overall best performers
            f.write("OVERALL BEST PERFORMERS:\n")
            f.write("-" * 40 + "\n")
            
            # Find best model for each task
            best_cifar10 = {'model': '', 'accuracy': 0}
            best_cifar100 = {'model': '', 'accuracy': 0}
            
            for model_name, tasks in self.results.items():
                if 'task_1_cifar10' in tasks:
                    acc = tasks['task_1_cifar10']['best_val_acc']
                    if acc > best_cifar10['accuracy']:
                        best_cifar10 = {'model': model_name, 'accuracy': acc}
                
                if 'task_2_cifar100' in tasks:
                    acc = tasks['task_2_cifar100']['best_val_acc']
                    if acc > best_cifar100['accuracy']:
                        best_cifar100 = {'model': model_name, 'accuracy': acc}
            
            f.write(f"Best CIFAR-10 Model: {best_cifar10['model']} ({best_cifar10['accuracy']:.2f}%)\n")
            f.write(f"Best CIFAR-100 Model: {best_cifar100['model']} ({best_cifar100['accuracy']:.2f}%)\n\n")
            
            # Model efficiency analysis
            f.write("MODEL EFFICIENCY ANALYSIS:\n")
            f.write("-" * 40 + "\n")
            
            efficiency_scores = []
            for model_name, tasks in self.results.items():
                if 'task_1_cifar10' in tasks:
                    params = tasks['task_1_cifar10']['total_params']
                    accuracy = tasks['task_1_cifar10']['best_val_acc']
                    efficiency = accuracy / (params / 1e6)  # Accuracy per million parameters
                    efficiency_scores.append((model_name, efficiency, accuracy, params/1e6))
            
            # Sort by efficiency
            efficiency_scores.sort(key=lambda x: x[1], reverse=True)
            
            for model_name, efficiency, accuracy, params in efficiency_scores:
                f.write(f"{model_name:15s} | Acc: {accuracy:6.2f}% | Params: {params:7.2f}M | "
                       f"Efficiency: {efficiency:.4f} Acc/Mparam\n")
            
            f.write("\n")
            
            # Progressive learning insights
            f.write("PROGRESSIVE LEARNING INSIGHTS:\n")
            f.write("-" * 40 + "\n")
            
            if 'CIN' in self.results:
                cin_c10 = self.results['CIN']['task_1_cifar10']['best_val_acc']
                cin_c100 = self.results['CIN']['task_2_cifar100']['best_val_acc']
                
                # Compare with non-progressive baselines
                f.write(f"CIN Performance:\n")
                f.write(f"  CIFAR-10: {cin_c10:.2f}%\n")
                f.write(f"  CIFAR-100: {cin_c100:.2f}%\n")
                
                # Calculate performance drop/gain
                baseline_accs = {}
                for model_name in ['ResNet18', 'MobileNetV2', 'DenseNet121']:
                    if model_name in self.results and 'task_2_cifar100' in self.results[model_name]:
                        baseline_accs[model_name] = self.results[model_name]['task_2_cifar100']['best_val_acc']
                
                if baseline_accs:
                    avg_baseline = sum(baseline_accs.values()) / len(baseline_accs)
                    relative_performance = ((cin_c100 - avg_baseline) / avg_baseline) * 100
                    
                    f.write(f"\nCIN vs Traditional Models on CIFAR-100:\n")
                    f.write(f"  Average Baseline: {avg_baseline:.2f}%\n")
                    f.write(f"  CIN Performance: {cin_c100:.2f}%\n")
                    f.write(f"  Relative Improvement: {relative_performance:+.2f}%\n")
            
            f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS:\n")
            f.write("-" * 40 + "\n")
            
            # Based on different criteria
            if efficiency_scores:
                criteria = {
                    'Highest Accuracy': max(efficiency_scores, key=lambda x: x[2])[0],
                    'Most Efficient': efficiency_scores[0][0],
                    'Best for Progressive Learning': 'CIN' if 'CIN' in self.results else efficiency_scores[0][0],
                    'Best Trade-off': efficiency_scores[min(len(efficiency_scores)//2, 2)][0]
                }
                
                for criterion, model in criteria.items():
                    f.write(f"{criterion:25s}: {model}\n")
            
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")
        
        print(f"Summary report saved to {report_path}")

# ============================ MAIN EXECUTION ============================
def main():
    """Main function to run comprehensive experiments"""
    
    print("\n" + "="*80)
    print("COMPREHENSIVE PROGRESSIVE LEARNING EXPERIMENT")
    print("Comparing Columnar Independent Networks with Various Architectures")
    print("="*80)
    
    # Initialize experiment runner
    runner = ExperimentRunner(root='./data', results_dir='./experiment_results')
    
    # Run progressive learning experiment
    print("\nRunning progressive learning experiment...")
    results = runner.run_progressive_experiment(
        datasets=['cifar10', 'cifar100'],
        sample_fraction=0.5,
        batch_size=64,
        num_epochs=30
    )
    
    # Run dataset size experiments
    print("\nRunning dataset size experiments...")
    print("\n1. CIFAR-10 Dataset Size Experiment")
    size_results_cifar10 = runner.run_dataset_size_experiment(
        dataset='cifar10',
        sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
        batch_size=64,
        num_epochs=20
    )
    
    print("\n2. CIFAR-100 Dataset Size Experiment")
    size_results_cifar100 = runner.run_dataset_size_experiment(
        dataset='cifar100',
        sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
        batch_size=64,
        num_epochs=20
    )
    
    # Generate summary report
    runner.generate_summary_report()
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)
    print(f"Results saved to: {runner.results_dir}")
    print(f"Models saved to: {os.path.join(runner.results_dir, 'trained_models')}")
    print(f"Visualizations saved to: {os.path.join(runner.results_dir, 'visualizations')}")
    print(f"Metrics saved to: {os.path.join(runner.results_dir, 'performance_metrics')}")
    print("\nGenerated visualizations:")
    print(" 1. training_time_comparison_improved.png - Improved training time visualization")
    print(" 2. training_time_combined.png - Combined training time analysis")
    print(" 3. confusion_matrix_*.png - Confusion matrices for each model and dataset")
    print(" 4. dataset_size_analysis_*.png - Dataset size vs accuracy/training time")
    print(" 5. efficiency_vs_size_*.png - Model efficiency analysis")
    print(" 6. per_class_accuracy_summary.png - Per-class accuracy distribution")
    print(" 7. accuracy_comparison.png - Model accuracy comparison")
    print(" 8. training_curves.png - Training curves")
    print(" 9. complexity_vs_accuracy.png - Complexity vs accuracy")
    print("10. progressive_analysis.png - Progressive learning analysis")
    print("11. multi_task_comparison.png - Multi-task comparison")
    print("\nSummary report: analysis_summary.txt")
    print("="*80)

def quick_test():
    """Run a quick test to verify everything works"""
    print("Running quick test with small datasets...")
    
    runner = ExperimentRunner(root='./data', results_dir='./results_quick_test')
    
    # Quick test with minimal settings
    results = runner.run_progressive_experiment(
        datasets=['cifar10'],
        sample_fraction=0.01,
        batch_size=32,
        num_epochs=3
    )
    
    # Quick dataset size test
    runner.run_dataset_size_experiment(
        dataset='cifar10',
        sizes=[0.1, 0.5],
        batch_size=32,
        num_epochs=2
    )
    
    print("\nQuick test completed!")
    print(f"Results saved to: {runner.results_dir}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run comprehensive progressive learning experiments')
    parser.add_argument('--mode', choices=['quick', 'full', 'test'], 
                       default='full', help='Experiment mode')
    parser.add_argument('--datasets', nargs='+', default=['cifar10', 'cifar100'],
                       help='Datasets to use')
    parser.add_argument('--sample_fraction', type=float, default=0.5,
                       help='Fraction of dataset to use')
    parser.add_argument('--run_size_experiment', action='store_true',
                       help='Run dataset size experiments')
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        quick_test()
    elif args.mode == 'test':
        # Test individual component
        print("Testing mode...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")
        
        # Test model creation
        models = {
            'CIN': ColumnarIndependentNetwork([10, 100]),
            'AutoEncoderClassifier': AutoEncoderClassifier(10),
            'BasicConvNet': BasicConvNet(10),
            'ResNet18': get_resnet(10),
            'MobileNetV2': get_mobilenet(10),
            'DenseNet121': get_densenet(10)
        }
        
        for name, model in models.items():
            total_params = sum(p.numel() for p in model.parameters())
            print(f"{name:25s}: {total_params:,} parameters")
        
        print("\nModel creation test passed!")
    else:
        # Run full experiment
        main()