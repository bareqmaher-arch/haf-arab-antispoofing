"""AASIST on the raw waveform (Jung et al., ICASSP 2022) -- the baseline that ASVspoof 5 ships.

Re-implemented here, following the published architecture and the official AASIST.conf sizes:
fixed mel-spaced sinc filters (70 x 129 taps) -> 6 residual blocks -> spectral and temporal graph
attention -> two branches of heterogeneous stacking graph attention with a master node -> readout of
[T_max, T_avg, S_max, S_avg, master] -> 2-way output. Input: 64600 samples (~4.04 s at 16 kHz).

Used only for the reviewer-requested comparison with a published ASVspoof-5 system trained on OUR
protocols. Output convention matches the rest of the repo: index 1 = spoof.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- sinc front-end
class SincConv(nn.Module):
    """Fixed band-pass sinc filters on a mel-spaced grid (not learned, as in official AASIST)."""

    def __init__(self, out_channels: int = 70, kernel_size: int = 128, sample_rate: int = 16000):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        nfft = 512
        f = int(sample_rate / 2) * np.linspace(0, 1, int(nfft / 2) + 1)
        fmel = 2595 * np.log10(1 + f / 700)
        filbandwidthsmel = np.linspace(np.min(fmel), np.max(fmel), out_channels + 1)
        filbandwidthsf = 700 * (10 ** (filbandwidthsmel / 2595) - 1)
        hsupp = torch.arange(-(kernel_size - 1) / 2, (kernel_size - 1) / 2 + 1)
        band_pass = torch.zeros(out_channels, kernel_size)
        for i in range(out_channels):
            fmin, fmax = filbandwidthsf[i], filbandwidthsf[i + 1]
            h_high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * hsupp.numpy() / sample_rate)
            h_low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * hsupp.numpy() / sample_rate)
            hideal = h_high - h_low
            band_pass[i] = torch.from_numpy(np.hamming(kernel_size) * hideal).float()
        self.register_buffer("filters", band_pass.view(out_channels, 1, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: [B, 1, N]
        return F.conv1d(x, self.filters, padding=0)


# ----------------------------------------------------------------------------- encoder
class ResidualBlock(nn.Module):
    def __init__(self, nb_filts: tuple[int, int], first: bool = False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1))
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1))
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(1, 3), padding=(0, 1))
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        identity = x
        out = x if self.first else self.selu(self.bn1(x))
        out = self.conv1(out)
        out = self.selu(self.bn2(out))
        out = self.conv2(out)
        if self.downsample:
            identity = self.conv_downsample(identity)
        return self.mp(out + identity)


# ----------------------------------------------------------------------------- graph layers
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_normal_(self.att_weight)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x):                                       # [B, N, D]
        x = self.drop(x)
        n = x.size(1)
        pair = x.unsqueeze(2).expand(-1, -1, n, -1) * x.unsqueeze(1).expand(-1, n, -1, -1)
        att = torch.tanh(self.att_proj(pair)) @ self.att_weight  # [B, N, N, 1]
        att = F.softmax(att / self.temp, dim=-2).squeeze(-1)     # [B, N, N]
        out = self.proj_with_att(att @ x) + self.proj_without_att(x)
        out = self.bn(out.transpose(1, 2)).transpose(1, 2)
        return self.act(out)


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous graph attention over temporal + spectral nodes with a master node."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.empty(out_dim, 1))
        for w in (self.att_weight11, self.att_weight22, self.att_weight12, self.att_weightM):
            nn.init.xavier_normal_(w)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x1, x2, master):
        n1 = x1.size(1)
        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = self.drop(torch.cat([x1, x2], dim=1))                # [B, N, D]
        n = x.size(1)
        pair = x.unsqueeze(2).expand(-1, -1, n, -1) * x.unsqueeze(1).expand(-1, n, -1, -1)
        h = torch.tanh(self.att_proj(pair))                      # [B, N, N, out]
        a11 = h[:, :n1, :n1] @ self.att_weight11
        a22 = h[:, n1:, n1:] @ self.att_weight22
        a12 = h[:, :n1, n1:] @ self.att_weight12
        a21 = h[:, n1:, :n1] @ self.att_weight12
        top = torch.cat([a11, a12], dim=2)
        bot = torch.cat([a21, a22], dim=2)
        att = torch.cat([top, bot], dim=1).squeeze(-1) / self.temp
        att = F.softmax(att, dim=-1)                              # [B, N, N]

        # master node update (attends over all nodes)
        am = torch.tanh(self.att_projM(x * master)) @ self.att_weightM   # [B, N, 1]
        am = F.softmax(am / self.temp, dim=1)
        master = self.proj_with_attM((am.transpose(1, 2) @ x)) + self.proj_without_attM(master)

        out = self.proj_with_att(att @ x) + self.proj_without_att(x)
        out = self.act(self.bn(out.transpose(1, 2)).transpose(1, 2))
        return out[:, :n1], out[:, n1:], master


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: float = 0.3):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = torch.sigmoid(self.proj(self.drop(h)))          # [B, N, 1]
        n_keep = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n_keep, dim=1)
        h = h * scores
        return torch.gather(h, 1, idx.expand(-1, -1, h.size(-1)))


# ----------------------------------------------------------------------------- model
class AASIST(nn.Module):
    def __init__(self, filts=(70, (1, 32), (32, 32), (32, 64), (64, 64)), gat_dims=(64, 32),
                 pool_ratios=(0.5, 0.7, 0.5, 0.5), temperatures=(2.0, 2.0, 100.0, 100.0),
                 first_conv: int = 128):
        super().__init__()
        self.conv_time = SincConv(filts[0], first_conv)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.encoder = nn.Sequential(
            ResidualBlock(filts[1], first=True), ResidualBlock(filts[2]), ResidualBlock(filts[3]),
            ResidualBlock(filts[4]), ResidualBlock(filts[4]), ResidualBlock(filts[4]))
        c = filts[-1][-1]
        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, c))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.GAT_layer_S = GraphAttentionLayer(c, gat_dims[0], temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(c, gat_dims[0], temperatures[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperatures[2])
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.out_layer = nn.Linear(5 * gat_dims[1], 2)
        # master nodes are gat_dims[0]-wide; the Htrg layers project them to gat_dims[1]
        self.embedding_dim = 5 * gat_dims[1]

    def _branch(self, out_T, out_S, master, l1, l2, pool_S, pool_T):
        t, s, m = l1(out_T, out_S, master)
        s, t = pool_S(s), pool_T(t)
        t_aug, s_aug, m_aug = l2(t, s, m)
        return t + t_aug, s + s_aug, m + m_aug

    def forward(self, x: torch.Tensor):                          # x: [B, N] waveform
        x = self.conv_time(x.unsqueeze(1))                       # [B, 70, T]
        x = x.unsqueeze(1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.selu(self.first_bn(x))
        e = self.encoder(x)                                      # [B, C, F, T]

        e_S, _ = torch.max(torch.abs(e), dim=3)
        e_S = e_S.transpose(1, 2) + self.pos_S[:, : e_S.size(2)]
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        e_T, _ = torch.max(torch.abs(e), dim=2)
        out_T = self.pool_T(self.GAT_layer_T(e_T.transpose(1, 2)))

        B = x.size(0)
        t1, s1, m1 = self._branch(out_T, out_S, self.master1.expand(B, -1, -1),
                                  self.HtrgGAT_layer_ST11, self.HtrgGAT_layer_ST12,
                                  self.pool_hS1, self.pool_hT1)
        t2, s2, m2 = self._branch(out_T, out_S, self.master2.expand(B, -1, -1),
                                  self.HtrgGAT_layer_ST21, self.HtrgGAT_layer_ST22,
                                  self.pool_hS2, self.pool_hT2)
        t1, t2 = self.drop_way(t1), self.drop_way(t2)
        s1, s2 = self.drop_way(s1), self.drop_way(s2)
        m1, m2 = self.drop_way(m1), self.drop_way(m2)
        out_T = torch.max(t1, t2)
        out_S = torch.max(s1, s2)
        master = torch.max(m1, m2)
        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = out_T.mean(dim=1)
        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = out_S.mean(dim=1)
        hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
        return self.out_layer(self.drop(hidden)), hidden


if __name__ == "__main__":
    m = AASIST()
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    y, h = m(torch.randn(2, 64600))
    print(f"AASIST params={n:,}  out={tuple(y.shape)}  emb={tuple(h.shape)}")
    assert math.isfinite(float(y.sum()))
