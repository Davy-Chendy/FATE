"""Exercise the classification update on CPU with a tiny residual network."""

import torch
from torch import nn
from torchvision.ops import StochasticDepth

from tta_library.consistency import ConsistencyTTA, collect_params, configure_model


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(8, 8), nn.GELU(), StochasticDepth(0.5, "row"))
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.norm(x + self.branch(x)))

    def forward_consistency_logits(self, x):
        return self(x)


def example():
    torch.manual_seed(7)
    model = configure_model(TinyClassifier())
    params, names = collect_params(model)
    optimizer = torch.optim.SGD(params, lr=0.05, momentum=0.9)
    adapter = ConsistencyTTA(model, optimizer, save_initial_state=True)
    batch = torch.randn(16, 8)
    with torch.no_grad():
        before = model.eval()(batch)
        state = {n: p.detach().clone() for n, p in model.named_parameters()}
        prediction = adapter(batch)
    torch.testing.assert_close(prediction, before, rtol=0, atol=0)
    updated = [n for n, p in model.named_parameters() if not torch.equal(state[n], p)]
    assert updated == names == ["norm.weight", "norm.bias"]
    assert optimizer.state
    adapter.reset()
    assert not optimizer.state
    torch.testing.assert_close(model.eval()(batch), before, rtol=0, atol=0)
    return updated


if __name__ == "__main__":
    print("CPU check passed. Updated", ", ".join(example()))
