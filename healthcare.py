import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import scallopy
import random
import pandas as pd

# ============================================================
# 1. THE NEURAL BIT: ResNet-style Task Perception
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
            nn.ReLU(),
            nn.Linear(size, size)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))

class AdvancedDiagnosisModel(nn.Module):
    def __init__(self, input_size=10, output_size=3):
        super().__init__()
        self.input_layer = nn.Linear(input_size, 64)
        self.res_layers = nn.Sequential(ResidualBlock(64), ResidualBlock(64))
        self.dropout = nn.Dropout(0.2)
        self.output_layer = nn.Linear(64, output_size)

    def forward(self, x):
        x = torch.relu(self.input_layer(x))
        x = self.res_layers(x)
        x = self.dropout(x)
        return self.output_layer(x)

# ============================================================
# 2. THE DATASET: Multi-modal Records
# ============================================================
class MedicalDataset(Dataset):
    def __init__(self, n=2000):
        self.X = torch.randn(n, 10)
        # Feature 9: Allergy indicator (0=No, 1=Yes)
        self.X[:, 9] = (torch.rand(n) < 0.3).float() 
        self.y = torch.randint(0, 3, (n,))

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ============================================================
# 3. REASONING ENGINE: Symbolic Guardrail
# ============================================================
def setup_nesy_logic():
    ctx = scallopy.ScallopContext(provenance="topkproofs")
    ctx.add_relation("diagnosis", (int, str))
    ctx.add_relation("patient_has_allergy", (int,))
    ctx.add_program("""
      rel safety_violation(id) :- diagnosis(id, "Amoxicillin"), patient_has_allergy(id)
    """)
    return ctx

# ============================================================
# 4. EVALUATION FUNCTION: Logical Consistency Audit
# ============================================================
def run_validation(model, test_size=400):
    model.eval()
    test_features = torch.randn(test_size, 10)
    test_features[:, 9] = (torch.rand(test_size) < 0.4).float()
    test_labels = torch.randint(0, 3, (test_size,))
    
    correct = 0
    violations = 0
    allergies = (test_features[:, 9] > 0.5).sum().item()
    
    with torch.no_grad():
        for i in range(test_size):
            probs = torch.softmax(model(test_features[i:i+1]), dim=-1)
            pred = torch.argmax(probs, dim=1).item()
            if pred == test_labels[i].item(): correct += 1
            
            # Symbolic check
            ctx = setup_nesy_logic()
            diag_str = ["Cold", "Flu", "Amoxicillin"][pred]
            ctx.add_facts("diagnosis", [(1.0, (0, diag_str))])
            if test_features[i, 9] > 0.5: ctx.add_facts("patient_has_allergy", [(None, (0,))])
            ctx.run()
            if list(ctx.relation("safety_violation")): violations += 1

    acc = (correct / test_size) * 100
    cons = (1 - (violations / allergies)) * 100 if allergies > 0 else 100
    return acc, cons

# ============================================================
# 5. EXPERIMENT SWEEP: Comparing Reasoning Rigour
# ============================================================
def run_experiment_sweep():
    # Weights: 0 (Pure Neural), 30 (Balanced), 150 (Hard Constraint)
    logic_weights = [0.0, 30.0, 150.0]
    results_log = []

    print("\n" + "="*50)
    print("NEUROSYMBOLIC HYPERPARAMETER SWEEP")
    print("="*50)

    for weight in logic_weights:
        print(f"\n[RUN] Training with Logic Weight: {weight}")
        model = AdvancedDiagnosisModel()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        loader = DataLoader(MedicalDataset(2500), batch_size=32, shuffle=True)
        
        for epoch in range(12): # Sufficient epochs for a sweep
            for features, labels in loader:
                optimizer.zero_grad()
                logits = model(features)
                probs = torch.softmax(logits, dim=-1)
                
                # Symbolic Logic Audit
                ctx = setup_nesy_logic()
                diag_facts = [(probs[b][0], (b, "Cold")) for b in range(len(features))] + \
                             [(probs[b][1], (b, "Flu")) for b in range(len(features))] + \
                             [(probs[b][2], (b, "Amoxicillin")) for b in range(len(features))]
                ctx.add_facts("diagnosis", diag_facts)
                
                allergy_facts = [(None, (idx,)) for idx, f in enumerate(features) if f[9] > 0.5]
                if allergy_facts: ctx.add_facts("patient_has_allergy", allergy_facts)
                
                ctx.run()
                v_tensors = [p for (p, _) in list(ctx.relation("safety_violation")) if isinstance(p, torch.Tensor)]
                
                logic_loss = torch.sum(torch.stack(v_tensors)) if v_tensors else torch.tensor(0.0, requires_grad=True)
                loss = nn.CrossEntropyLoss()(logits, labels) + (weight * logic_loss)
                loss.backward()
                optimizer.step()

        acc, cons = run_validation(model)
        results_log.append({"Weight": weight, "Pattern Acc": f"{acc:.2f}%", "Logical Consistency": f"{cons:.2f}%"})

    print("\n" + "="*60)
    print(pd.DataFrame(results_log).to_string(index=False))
    print("="*60)

if __name__ == "__main__":
    run_experiment_sweep()