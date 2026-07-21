import numpy as np
import torch

from vb_agent.train import train_one_epoch


class _TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, batch):
        b = batch["y_cancer"].shape[0]
        cancer = self.weight.expand(b)
        subtype = torch.stack([self.weight, -self.weight, self.weight * 0], dim=0).expand(b, -1)
        return {"cancer_logit": cancer, "sub_logits": subtype, "heat_tiles": torch.zeros((b, 1))}


def test_passed_adamw_retains_epoch_state():
    model = _TinyTeacher()
    batch = {
        "y_cancer": torch.ones(2),
        "has_sub": torch.zeros(2, dtype=torch.bool),
        "y_sub": torch.zeros(2, dtype=torch.long),
        "pet_hot": [np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)],
    }
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    train_one_epoch(model, batch, lr=1e-3, lam_hotspot=0.0, optimizer=optimiser, weight_decay=0.01)
    train_one_epoch(model, batch, lr=1e-3, lam_hotspot=0.0, optimizer=optimiser, weight_decay=0.01)
    state = optimiser.state[model.weight]
    assert int(state["step"].item()) == 2
