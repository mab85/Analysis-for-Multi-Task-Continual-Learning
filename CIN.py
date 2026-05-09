
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset, Dataset
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import time
import random

# --------------------------- Reproducibility ---------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
set_seed(42)

# --------------------------- Setup ---------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

os.makedirs('tables', exist_ok=True)

# --------------------------- Transforms ---------------------------
def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

# --------------------------- DataLoaders ---------------------------
def get_cifar10_loaders(batch_size=64, sample_fraction=1.0, train_shuffle=True):
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                             transform=get_transforms(True))
    if sample_fraction < 1.0:
        indices = np.random.choice(len(train_set), int(len(train_set)*sample_fraction), replace=False)
        train_set = Subset(train_set, indices)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=train_shuffle)
    val_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                           transform=get_transforms(False))
    val_loader = DataLoader(val_set, batch_size=batch_size*2, shuffle=False)
    return train_loader, val_loader

def get_cifar100_loaders(batch_size=64, sample_fraction=1.0, train_shuffle=True):
    train_set = torchvision.datasets.CIFAR100(root='./data', train=True, download=True,
                                              transform=get_transforms(True))
    if sample_fraction < 1.0:
        indices = np.random.choice(len(train_set), int(len(train_set)*sample_fraction), replace=False)
        train_set = Subset(train_set, indices)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=train_shuffle)
    val_set = torchvision.datasets.CIFAR100(root='./data', train=False, download=True,
                                            transform=get_transforms(False))
    val_loader = DataLoader(val_set, batch_size=batch_size*2, shuffle=False)
    return train_loader, val_loader

# --------------------------- Label Remapping for Split Tasks ---------------------------
class RemappedSubset(Dataset):
    def __init__(self, dataset, indices, class_offset, num_classes=10):
        self.dataset = dataset
        self.indices = indices
        self.class_offset = class_offset
        self.num_classes = num_classes
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        new_label = label - self.class_offset
        assert 0 <= new_label < self.num_classes, f"Remapped label {new_label} out of range"
        return img, new_label

def get_split_cifar100_loaders(task_id, batch_size=64, num_classes_per_task=10):
    class_start = task_id * num_classes_per_task
    class_end = (task_id + 1) * num_classes_per_task
    full_train = torchvision.datasets.CIFAR100(root='./data', train=True, download=True,
                                               transform=get_transforms(True))
    full_val = torchvision.datasets.CIFAR100(root='./data', train=False, download=True,
                                             transform=get_transforms(False))
    train_indices = [i for i, (_, label) in enumerate(full_train) if class_start <= label < class_end]
    val_indices = [i for i, (_, label) in enumerate(full_val) if class_start <= label < class_end]
    train_dataset = RemappedSubset(full_train, train_indices, class_offset=class_start, num_classes=num_classes_per_task)
    val_dataset = RemappedSubset(full_val, val_indices, class_offset=class_start, num_classes=num_classes_per_task)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False)
    return train_loader, val_loader

# --------------------------- Model Architectures ---------------------------
class IndependentColumn(nn.Module):
    def __init__(self, num_classes=10):
        super(IndependentColumn, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(0.3),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(0.4),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(0.5),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(512, num_classes)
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

class AutoEncoderClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(AutoEncoderClassifier, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1), nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(128, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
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
            return self.classifier(encoded)

class BasicConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super(BasicConvNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_resnet(num_classes=10):
    from torchvision.models import resnet18
    model = resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_mobilenet(num_classes=10):
    from torchvision.models import mobilenet_v2
    model = mobilenet_v2(pretrained=False)
    model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def get_densenet(num_classes=10):
    from torchvision.models import densenet121
    model = densenet121(pretrained=False)
    model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model

# --------------------------- EWC and GEM Wrappers ---------------------------
class EWCWrapper(nn.Module):
    def __init__(self, base_model, ewc_lambda=1000):
        super().__init__()
        self.base_model = base_model
        self.ewc_lambda = ewc_lambda
        self.fisher = {}
        self.optimal_params = {}
    def update_fisher(self, train_loader, device):
        for name, param in self.base_model.named_parameters():
            if param.requires_grad:
                self.fisher[name] = torch.zeros_like(param)
                self.optimal_params[name] = param.data.clone()
        self.base_model.eval()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            self.base_model.zero_grad()
            outputs = self.base_model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            loss.backward()
            for name, param in self.base_model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad.data ** 2 / len(train_loader)
    def ewc_loss(self):
        loss = 0
        for name, param in self.base_model.named_parameters():
            if name in self.fisher and name in self.optimal_params:
                if param.shape != self.optimal_params[name].shape:
                    continue
                loss += (self.fisher[name] * (param - self.optimal_params[name])**2).sum()
        return self.ewc_lambda * loss
    def forward(self, x):
        return self.base_model(x)

class GEMWrapper(nn.Module):
    def __init__(self, base_model, memory_size=200):
        super().__init__()
        self.base_model = base_model
        self.memory = []
        self.memory_size = memory_size
    def store_memory(self, inputs, targets):
        for i in range(len(inputs)):
            if len(self.memory) < self.memory_size:
                self.memory.append((inputs[i].cpu(), targets[i].cpu()))
            else:
                p = random.random()
                if p < 0.5:
                    idx = random.randint(0, self.memory_size - 1)
                    self.memory[idx] = (inputs[i].cpu(), targets[i].cpu())
    def gem_grad_projection(self, current_grads, device):
        if len(self.memory) == 0:
            return current_grads
        mem_inputs = torch.stack([m[0] for m in self.memory]).to(device)
        mem_targets = torch.tensor([m[1] for m in self.memory]).to(device)
        mem_outputs = self.base_model(mem_inputs)
        mem_loss = nn.CrossEntropyLoss()(mem_outputs, mem_targets)
        mem_grads = torch.autograd.grad(mem_loss, self.base_model.parameters(), retain_graph=True)
        dot = 0
        for cg, mg in zip(current_grads, mem_grads):
            if cg is not None and mg is not None:
                dot += (cg * mg).sum()
        if dot < 0:
            scale = 0.5
            for cg in current_grads:
                if cg is not None:
                    cg.mul_(scale)
        return current_grads
    def forward(self, x):
        return self.base_model(x)

# --------------------------- Training & Evaluation ---------------------------
def train_model(model, train_loader, val_loader, num_epochs=30, lr=0.001, is_cin=False, task_idx=0,
                ewc_wrapper=None, gem_wrapper=None):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    for epoch in range(num_epochs):
        model.train()
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch+1}', leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            if is_cin:
                outputs = model(inputs, task_idx)
            else:
                outputs = model(inputs)
            loss = criterion(outputs, targets)
            if ewc_wrapper is not None and hasattr(ewc_wrapper, 'ewc_loss'):
                loss += ewc_wrapper.ewc_loss()
            loss.backward()
            if gem_wrapper is not None:
                current_grads = [p.grad for p in model.parameters() if p.grad is not None]
                gem_wrapper.gem_grad_projection(current_grads, device)
            optimizer.step()
            if gem_wrapper is not None:
                gem_wrapper.store_memory(inputs, targets)
        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                if is_cin:
                    outputs = model(inputs, task_idx)
                else:
                    outputs = model(inputs)
                _, pred = outputs.max(1)
                total += targets.size(0)
                correct += (pred == targets).sum().item()
        acc = 100.0 * correct / total
        if acc > best_acc:
            best_acc = acc
    return best_acc

def evaluate_model(model, loader, is_cin=False, task_idx=0):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if is_cin:
                outputs = model(inputs, task_idx)
            else:
                outputs = model(inputs)
            _, pred = outputs.max(1)
            total += targets.size(0)
            correct += (pred == targets).sum().item()
    return 100.0 * correct / total

# --------------------------- Main: Table 2 and Table 3 only ---------------------------
def main():
    # Model specifications (all six architectures + EWC/GEM)
    model_specs = {
        'CIN': (lambda nc: ColumnarIndependentNetwork([nc]), True, None),
        'AutoEncoderClassifier': (lambda nc: AutoEncoderClassifier(nc), False, None),
        'BasicConvNet': (lambda nc: BasicConvNet(nc), False, None),
        'ResNet18': (lambda nc: get_resnet(nc), False, None),
        'MobileNetV2': (lambda nc: get_mobilenet(nc), False, None),
        'DenseNet121': (lambda nc: get_densenet(nc), False, None),
        'ResNet18+EWC': (lambda nc: EWCWrapper(get_resnet(nc), ewc_lambda=1000), False, 'ewc'),
        'ResNet18+GEM': (lambda nc: GEMWrapper(get_resnet(nc), memory_size=200), False, 'gem'),
    }
    model_names = list(model_specs.keys())

    print("\n" + "="*80)
    print("Table 1b: Progressive Learning (CIFAR-10 → CIFAR-100) with Multi‑Head Output")
    print("="*80)

    progressive_results = {}
    for name in model_names:
        builder, is_cin, baseline_type = model_specs[name]
        print(f"\nProgressive training: {name}")
        
        if is_cin:
            # CIN: separate columns
            model = builder(10)
            train_loader, val_loader = get_cifar10_loaders(batch_size=64, sample_fraction=0.5)
            acc_c10 = train_model(model, train_loader, val_loader, num_epochs=30, lr=0.001,
                                  is_cin=True, task_idx=0)
            peak_c10 = acc_c10
            # Add second column for CIFAR-100
            old_state = model.state_dict()
            model = ColumnarIndependentNetwork([10, 100])
            for key in old_state:
                if 'columns.0.' in key:
                    model.state_dict()[key.replace('columns.0.', 'columns.0.')].copy_(old_state[key])
            model.to(device)
            train_loader, val_loader = get_cifar100_loaders(batch_size=64, sample_fraction=0.5)
            acc_c100 = train_model(model, train_loader, val_loader, num_epochs=30, lr=0.001,
                                   is_cin=True, task_idx=1)
            _, val_loader_c10 = get_cifar10_loaders(batch_size=64, sample_fraction=0.2)
            final_c10 = evaluate_model(model, val_loader_c10, is_cin=True, task_idx=0)
        else:
            # Multi‑head approach for non‑CIN models
            base_model = builder(10)
            # Save original head (last linear layer)
            if name == 'ResNet18':
                original_head = base_model.fc
                in_features = original_head.in_features
            elif name == 'MobileNetV2':
                original_head = base_model.classifier[1]
                in_features = original_head.in_features
            elif name == 'DenseNet121':
                original_head = base_model.classifier
                in_features = original_head.in_features
            elif name == 'AutoEncoderClassifier':
                original_head = base_model.classifier[-1]
                in_features = original_head.in_features
            elif name == 'BasicConvNet':
                original_head = base_model.classifier[-1]
                in_features = original_head.in_features
            else:
                # EWC/GEM wrappers
                if hasattr(base_model, 'base_model'):
                    base_inner = base_model.base_model
                    if 'ResNet18' in name:
                        original_head = base_inner.fc
                        in_features = original_head.in_features
                    else:
                        original_head = base_inner.classifier[-1]
                        in_features = original_head.in_features
                else:
                    original_head = base_model.fc if hasattr(base_model, 'fc') else base_model.classifier[-1]
                    in_features = original_head.in_features
            
            # Train on CIFAR-10
            train_loader, val_loader = get_cifar10_loaders(batch_size=64, sample_fraction=0.5)
            if baseline_type == 'ewc':
                model_for_training = base_model.base_model
                ewc_wrapper = base_model
                acc_c10 = train_model(model_for_training, train_loader, val_loader, num_epochs=30, lr=0.001,
                                      is_cin=False, task_idx=0, ewc_wrapper=ewc_wrapper, gem_wrapper=None)
                ewc_wrapper.update_fisher(train_loader, device)
            elif baseline_type == 'gem':
                model_for_training = base_model
                gem_wrapper = base_model
                acc_c10 = train_model(model_for_training, train_loader, val_loader, num_epochs=30, lr=0.001,
                                      is_cin=False, task_idx=0, ewc_wrapper=None, gem_wrapper=gem_wrapper)
            else:
                model_for_training = base_model
                acc_c10 = train_model(model_for_training, train_loader, val_loader, num_epochs=30, lr=0.001,
                                      is_cin=False, task_idx=0, ewc_wrapper=None, gem_wrapper=None)
            peak_c10 = acc_c10
            
            # Replace final linear layer for 100 classes
            new_head = nn.Linear(in_features, 100)
            if baseline_type is None:
                if name == 'ResNet18':
                    base_model.fc = new_head
                elif name == 'MobileNetV2':
                    base_model.classifier[1] = new_head
                elif name == 'DenseNet121':
                    base_model.classifier = new_head
                elif name == 'AutoEncoderClassifier':
                    base_model.classifier[-1] = new_head
                elif name == 'BasicConvNet':
                    base_model.classifier[-1] = new_head
                model_for_training = base_model
                ewc_wrapper = None
                gem_wrapper = None
            elif baseline_type == 'ewc':
                base_model.base_model.fc = new_head
                model_for_training = base_model.base_model
                ewc_wrapper = base_model
                gem_wrapper = None
            elif baseline_type == 'gem':
                base_model.base_model.fc = new_head
                model_for_training = base_model
                ewc_wrapper = None
                gem_wrapper = base_model
            
            # Train on CIFAR-100
            train_loader, val_loader = get_cifar100_loaders(batch_size=64, sample_fraction=0.5)
            acc_c100 = train_model(model_for_training, train_loader, val_loader, num_epochs=30, lr=0.001,
                                   is_cin=False, task_idx=0, ewc_wrapper=ewc_wrapper, gem_wrapper=gem_wrapper)
            
            # Evaluate final CIFAR-10 accuracy using the original head
            _, val_loader_c10 = get_cifar10_loaders(batch_size=64, sample_fraction=0.2)
            if baseline_type is None:
                if name == 'ResNet18':
                    base_model.fc = original_head
                elif name == 'MobileNetV2':
                    base_model.classifier[1] = original_head
                elif name == 'DenseNet121':
                    base_model.classifier = original_head
                elif name == 'AutoEncoderClassifier':
                    base_model.classifier[-1] = original_head
                elif name == 'BasicConvNet':
                    base_model.classifier[-1] = original_head
                final_c10 = evaluate_model(base_model, val_loader_c10, is_cin=False, task_idx=0)
                # Restore new head (optional)
                if name == 'ResNet18':
                    base_model.fc = new_head
                elif name == 'MobileNetV2':
                    base_model.classifier[1] = new_head
                elif name == 'DenseNet121':
                    base_model.classifier = new_head
                elif name == 'AutoEncoderClassifier':
                    base_model.classifier[-1] = new_head
                elif name == 'BasicConvNet':
                    base_model.classifier[-1] = new_head
            elif baseline_type == 'ewc':
                base_model.base_model.fc = original_head
                final_c10 = evaluate_model(base_model.base_model, val_loader_c10, is_cin=False, task_idx=0)
                base_model.base_model.fc = new_head
            elif baseline_type == 'gem':
                base_model.base_model.fc = original_head
                final_c10 = evaluate_model(base_model, val_loader_c10, is_cin=False, task_idx=0)
                base_model.base_model.fc = new_head
        
        forgetting = peak_c10 - final_c10
        bwt = final_c10 - peak_c10
        progressive_results[name] = {'c10_final': final_c10, 'c100': acc_c100, 'forgetting': forgetting, 'bwt': bwt}
        print(f"{name}: C10={peak_c10:.1f}% -> {final_c10:.1f}%, Forgetting={forgetting:.1f}%, C100={acc_c100:.1f}%, BWT={bwt:.1f}")

    # Save Table 2
    table1b_data = [[n, f"{progressive_results[n]['c10_final']:.1f}", f"{progressive_results[n]['c100']:.1f}",
                     f"{progressive_results[n]['forgetting']:.1f}", f"{progressive_results[n]['bwt']:.1f}"] for n in model_names]
    df1b = pd.DataFrame(table1b_data, columns=['Model', 'CIFAR-10 Acc (%)', 'CIFAR-100 Acc (%)', 'Forgetting (%)', 'BWT'])
    df1b.to_csv('tables/table1b.csv', index=False)
    print("\nTable 1b saved to tables/table1b.csv")
    print("\n" + df1b.to_string(index=False))

    # ------------------- Table 3: 5‑task split (only selected models) -------------------
    print("\n" + "="*80)
    print("Table 2: 5-Task Split CIFAR-100 (10 classes per task)")
    print("="*80)
    split_specs = {
        'CIN': (lambda: ColumnarIndependentNetwork([10]*5), True),
        'AutoEncoderClassifier': (lambda: AutoEncoderClassifier(10), False),
        'ResNet18': (lambda: get_resnet(10), False),
        'ResNet18+EWC': (lambda: EWCWrapper(get_resnet(10)), False),
        'ResNet18+GEM': (lambda: GEMWrapper(get_resnet(10)), False),
    }
    table2_data = []
    for name, (builder, is_cin) in split_specs.items():
        print(f"\nSplit-task training: {name}")
        model = builder()
        # For EWC/GEM we skip due to per‑task complexity (can be added later)
        if 'EWC' in name or 'GEM' in name:
            print(f"Skipping {name} in split task (requires per‑task Fisher/memory).")
            continue
        acc_matrix = np.zeros((5, 5))
        for task_id in range(5):
            train_loader, val_loader = get_split_cifar100_loaders(task_id, batch_size=64, num_classes_per_task=10)
            if not is_cin and task_id > 0:
                if 'ResNet18' in name:
                    model.fc = nn.Linear(model.fc.in_features, 10)
                elif 'AutoEncoderClassifier' in name:
                    model.classifier[-1] = nn.Linear(256, 10)
            train_model(model, train_loader, val_loader, num_epochs=20, lr=0.001,
                        is_cin=is_cin, task_idx=task_id)
            for eval_task in range(task_id + 1):
                _, eval_loader = get_split_cifar100_loaders(eval_task, batch_size=64, num_classes_per_task=10)
                acc = evaluate_model(model, eval_loader, is_cin=is_cin, task_idx=eval_task)
                acc_matrix[task_id, eval_task] = acc
            print(f"After task {task_id+1}: {acc_matrix[task_id, :task_id+1]}")
        final_row = acc_matrix[-1]
        ACC = np.mean([final_row[j] for j in range(5) if final_row[j] > 0])
        bwt_sum, count = 0, 0
        for j in range(4):
            peak = max(acc_matrix[i][j] for i in range(j, 5) if acc_matrix[i][j] > 0)
            final = final_row[j]
            if final > 0 and peak > 0:
                bwt_sum += (final - peak)
                count += 1
        BWT = bwt_sum / count if count > 0 else 0
        fwt_sum = 0
        for j in range(1, 5):
            acc_before = acc_matrix[j-1][j] if acc_matrix[j-1][j] > 0 else 0
            if acc_before > 0:
                fwt_sum += (acc_before - 10.0)
        FWT = fwt_sum / 4 if 4 > 0 else 0
        params = sum(p.numel() for p in model.parameters()) / 1e6
        table2_data.append([name, f"{ACC:.1f}", f"{BWT:.1f}", f"{FWT:.1f}", f"{params:.2f}"])
        print(f"{name}: ACC={ACC:.1f}, BWT={BWT:.1f}, FWT={FWT:.1f}")
    df2 = pd.DataFrame(table2_data, columns=['Method', 'ACC (%)', 'BWT', 'FWT', 'Params (M)'])
    df2.to_csv('tables/table2.csv', index=False)
    print("\nTable 2 saved to tables/table2.csv")
    print("\n" + df2.to_string(index=False))

    print("\n" + "="*80)
    print("Experiments completed. Tables saved in 'tables/' folder.")
    print("="*80)

if __name__ == '__main__':
    main()
