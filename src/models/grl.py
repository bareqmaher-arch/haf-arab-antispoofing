"""Gradient Reversal Layer (DANN, Ganin & Lempitsky 2015) + auxiliary domain heads.

Used to make the shared embedding *invariant* to the spoof generator and the dialect, so the
spoof decision relies on generator/dialect-agnostic cues -> better cross-generator / cross-dialect
generalization. During the backward pass the GRL multiplies the gradient by ``-lambda``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class DomainHead(nn.Module):
    """GRL -> small MLP classifier over a nuisance factor (generator or dialect)."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, lambd: float) -> torch.Tensor:
        return self.net(grad_reverse(x, lambd))
