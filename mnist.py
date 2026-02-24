import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import scallopy
import pandas as pd

# ============================================================
# 1. ARCHITECTURE: The Perceiver
# ============================================================
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        features = self.conv(x).view(-1, 32 * 7 * 7)
        logits = self.fc(features)
        return logits, torch.softmax(logits, dim=-1)

# ============================================================
# 2. LOGIC ENGINE: The Differentiable Guardrail
# ============================================================
def get_even_context():
    ctx = scallopy.ScallopContext(provenance="difftopkproofs")
    ctx.add_relation("digit_pred", (int,))
    ctx.add_relation("is_even", (int,))
    ctx.add_facts("is_even", [(None, (i,)) for i in [0, 2, 4, 6, 8]])
    ctx.add_program("rel invalid_prediction() :- digit_pred(d), not is_even(d)")
    return ctx

# ============================================================
# 3. RESEARCH AUDIT: Training & Evaluation
# ============================================================
def run_high_intensity_research():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_loader = torch.utils.data.DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=1, shuffle=True)
    
    # Initialize Models
    baseline = MNISTNet()
    nesy = MNISTNet()
    nesy.load_state_dict(baseline.state_dict()) # Identical initialization

    opt_base = optim.Adam(baseline.parameters(), lr=0.0005)
    opt_nesy = optim.Adam(nesy.parameters(), lr=0.0005)
    ce_loss = nn.CrossEntropyLoss()

    print("\n--- Training: Neural Baseline vs. Neurosymbolic Guardrail ---")
    
    # Train for 5,000 samples for high convergence
    for i, (data, labels) in enumerate(train_loader):
        # BASELINE TRAINING
        opt_base.zero_grad()
        logits_b, _ = baseline(data)
        loss_b = ce_loss(logits_b, labels)
        loss_b.backward()
        opt_base.step()

        # NESY TRAINING
        opt_nesy.zero_grad()
        logits_n, probs_n = nesy(data)
        
        ctx = get_even_context()
        ctx.add_facts("digit_pred", [(probs_n[0][d], (d,)) for d in range(10)])
        ctx.run()
        
        invalid = list(ctx.relation("invalid_prediction"))
        logic_loss = invalid[0][0] if invalid else torch.tensor(0.0)
        
        # High logic weight (25.0) to enforce strict reasoning rigour
        loss_n = ce_loss(logits_n, labels) + (25.0 * logic_loss)
        loss_n.backward()
        opt_nesy.step()

        if i % 1000 == 0:
            print(f"Sample {i:04d} | Logic Loss: {logic_loss.item():.4f} | NeSy Total Loss: {loss_n.item():.4f}")
        if i >= 5000: break

    # ============================================================
    # FINAL AUDIT: Testing on Odd Digits
    # ============================================================
    print("\n" + "="*70)
    print(f"{'Input Digit':<12} | {'Baseline Pred':<15} | {'NeSy Pred':<15} | {'Audit Status'}")
    print("-" * 70)
    
    test_loader = torch.utils.data.DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=1)
    baseline.eval()
    nesy.eval()
    
    violations_base = 0
    violations_nesy = 0
    total_odd = 0

    with torch.no_grad():
        for data, labels in test_loader:
            if labels.item() % 2 != 0: # Focus on ODD numbers (The Conflict Zone)
                total_odd += 1
                _, p_b = baseline(data)
                _, p_n = nesy(data)
                pred_b = torch.argmax(p_b).item()
                pred_n = torch.argmax(p_n).item()

                if pred_b % 2 != 0: violations_base += 1
                if pred_n % 2 != 0: violations_nesy += 1
                
                if total_odd <= 10:
                    print(f"Digit {labels.item():<7} | {pred_b:<15} | {pred_n:<15} | {'Logic Enforced' if pred_n % 2 == 0 else 'Logic Failed'}")
            if total_odd >= 100: break

    print("-" * 70)
    print(f"Baseline Violation Rate: {(violations_base/total_odd)*100:.1f}%")
    print(f"NeSy Violation Rate:     {(violations_nesy/total_odd)*100:.1f}%")
    print("="*70)

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np

def visualize_logical_manifold(model, test_loader):
    model.eval()
    embeddings = []
    labels_list = []
    preds_list = []
    
    print("\n[Audit] Extracting internal representations for visualization...")
    
    with torch.no_grad():
        for i, (data, labels) in enumerate(test_loader):
            # We "hook" into the layer before the final classifier
            features = model.conv(data).view(-1, 32 * 7 * 7)
            internal_rep = model.fc[0:2](features) # Taking output after first FC+ReLU
            
            embeddings.append(internal_rep.numpy())
            labels_list.append(labels.item())
            
            _, probs = model(data)
            preds_list.append(torch.argmax(probs).item())
            
            if i >= 500: break # 500 points is plenty for a clear t-SNE

    # 2D Projection
    embeddings = np.concatenate(embeddings)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced_dims = tsne.fit_transform(embeddings)

    # Plotting
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(reduced_dims[:, 0], reduced_dims[:, 1], 
                         c=labels_list, cmap='tab10', alpha=0.6, edgecolors='none')
    plt.colorbar(scatter, label='Actual Digit (Labels)')
    
    # Highlight where the "Odd" digits went
    for i in range(len(labels_list)):
        if labels_list[i] % 2 != 0:
            plt.text(reduced_dims[i, 0], reduced_dims[i, 1], str(preds_list[i]), 
                     fontsize=8, color='red', weight='bold')

    plt.title("Neurosymbolic Manifold: Red numbers show Logic-Forced Predictions")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

if __name__ == "__main__":
    run_high_intensity_research()