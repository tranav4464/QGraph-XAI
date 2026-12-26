"""Phase 2 architecture and fair comparison arms for Kvasir v2."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    EfficientNet_B3_Weights,
    ResNet50_Weights,
    efficientnet_b3,
    resnet50,
)


ARMS = {"B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "A1", "A2", "A3", "A5"}


def grid_adjacency(size: int = 7, *, neighbours: bool = True) -> torch.Tensor:
    n = size * size
    adjacency = torch.eye(n, dtype=torch.float32)
    if neighbours:
        for row in range(size):
            for col in range(size):
                source = row * size + col
                if row + 1 < size:
                    target = (row + 1) * size + col
                    adjacency[source, target] = adjacency[target, source] = 1
                if col + 1 < size:
                    target = row * size + col + 1
                    adjacency[source, target] = adjacency[target, source] = 1
    degree = adjacency.sum(1)
    return degree.rsqrt()[:, None] * adjacency * degree.rsqrt()[None, :]


class SpatialLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GraphBlock(nn.Module):
    def __init__(self, width: int = 64, dropout: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        message = torch.matmul(adjacency, x)
        update = self.dropout(self.norm(F.relu(self.linear(message))))
        return x + update


class FourierHead(nn.Module):
    """Sixteen-parameter sinusoidal classical map on the same four angles."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(4, 4, bias=False)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.mix(angles))


class QuantumHead(nn.Module):
    """Four-qubit two-layer VQC; verify gradients on real training images."""

    def __init__(self, depth: int = 2, entangle: bool = True):
        super().__init__()
        import pennylane as qml

        self.depth = depth
        self.entangle = entangle
        self.angles = nn.Parameter(torch.empty(depth, 4, 2).uniform_(-0.1, 0.1))
        device = qml.device("default.qubit", wires=4, shots=None)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            for q in range(4):
                qml.RY(inputs[:, q], wires=q)
            for layer in range(depth):
                for q in range(4):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)
                if entangle:
                    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                        qml.CNOT(wires=(a, b))
            return tuple(qml.expval(qml.PauliZ(q)) for q in range(4))

        self.circuit = circuit

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        # CNN/GNN AMP is useful on 6 GB, but PennyLane's complex-half circuit
        # operations are experimental. Keep the four-qubit simulation in FP32.
        with torch.autocast(device_type=angles.device.type, enabled=False):
            expectations = self.circuit(angles.float(), self.angles.float())
            return torch.stack(expectations, dim=-1).float()


class QGraphModel(nn.Module):
    def __init__(self, arm: str, *, pretrained: bool = True, width: int = 64):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        self.arm = arm
        self.width = width
        self.uses_b3 = arm != "B2"
        self.uses_resnet = arm != "B1"
        if self.uses_b3:
            self.b3 = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None).features
        if self.uses_resnet:
            net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.resnet = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        if arm == "B1":
            self.classifier = nn.Linear(1536, 8)
        elif arm == "B2":
            self.classifier = nn.Linear(2048, 8)
        else:
            self.b3_project = nn.Conv2d(1536, width, 1, bias=False)
            self.resnet_project = nn.Conv2d(2048, width, 1, bias=False)
            self.fuse = nn.Sequential(nn.Conv2d(2 * width, width, 1), SpatialLayerNorm(width))
            if arm == "B4":
                self.spatial = nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), SpatialLayerNorm(width), nn.Dropout2d(0.2),
                    nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), SpatialLayerNorm(width), nn.Dropout2d(0.2),
                )
            elif arm == "B5":
                self.node_mlp = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, width), nn.ReLU(), nn.LayerNorm(width), nn.Dropout(0.2))
            elif arm in {"B6", "B7", "B8", "A1", "A2", "A3", "A5"}:
                self.gcn = nn.ModuleList([GraphBlock(width), GraphBlock(width)])
                self.register_buffer("adjacency", grid_adjacency(7, neighbours=arm != "A1"))
            if arm in {"B7", "B8", "A1", "A2", "A3", "A5"}:
                self.to_angles = nn.Linear(width, 4)
                if arm == "B7":
                    self.classical_4d = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
                elif arm == "A5":
                    self.classical_4d = FourierHead()
                else:
                    self.quantum = QuantumHead(depth=1 if arm == "A3" else 2, entangle=arm != "A2")
                self.classifier = nn.Linear(4, 8)
            else:
                self.classifier = nn.Linear(width, 8)
        self.set_stage("A")

    def set_stage(self, stage: str) -> None:
        if stage not in {"A", "B"}:
            raise ValueError(stage)
        for name in ("b3", "resnet"):
            if hasattr(self, name):
                module = getattr(self, name)
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        if stage == "B":
            if self.uses_b3:
                for parameter in self.b3[-1].parameters():
                    parameter.requires_grad_(True)
            if self.uses_resnet:
                for parameter in self.resnet[-1].parameters():
                    parameter.requires_grad_(True)
        self.stage = stage

    def train(self, mode: bool = True):
        super().train(mode)
        # Small batches must not alter ImageNet BatchNorm running statistics.
        if self.uses_b3:
            self.b3.eval()
        if self.uses_resnet:
            self.resnet.eval()
        return self

    def feature_maps(self, image: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        b3_map = self.b3(image) if self.uses_b3 else None
        res_map = self.resnet(image) if self.uses_resnet else None
        if b3_map is not None and b3_map.shape[1] != 1536:
            raise RuntimeError(f"Expected B3 1536 channels; got {tuple(b3_map.shape)}")
        if res_map is not None and res_map.shape[1] != 2048:
            raise RuntimeError(f"Expected ResNet 2048 channels; got {tuple(res_map.shape)}")
        return b3_map, res_map

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        b3_map, res_map = self.feature_maps(image)
        if self.arm == "B1":
            return self.classifier(b3_map.mean(dim=(2, 3)))
        if self.arm == "B2":
            return self.classifier(res_map.mean(dim=(2, 3)))
        # Both current 224-pixel backbones already emit 7x7 maps. Avoid an
        # identity adaptive-pool backward with a nondeterministic CUDA kernel.
        if b3_map.shape[-2:] != (7, 7):
            b3_map = F.adaptive_avg_pool2d(b3_map, (7, 7))
        if res_map.shape[-2:] != (7, 7):
            res_map = F.adaptive_avg_pool2d(res_map, (7, 7))
        b3_map = self.b3_project(b3_map)
        res_map = self.resnet_project(res_map)
        fused = self.fuse(torch.cat((b3_map, res_map), dim=1))
        if self.arm == "B3":
            pooled = fused.mean(dim=(2, 3))
        elif self.arm == "B4":
            pooled = self.spatial(fused).mean(dim=(2, 3))
        else:
            nodes = fused.flatten(2).transpose(1, 2)
            if self.arm == "B5":
                nodes = self.node_mlp(nodes)
            else:
                for block in self.gcn:
                    nodes = block(nodes, self.adjacency)
            pooled = nodes.mean(dim=1)
        if self.arm in {"B7", "B8", "A1", "A2", "A3", "A5"}:
            angles = torch.pi * torch.tanh(self.to_angles(pooled))
            pooled = self.classical_4d(angles) if self.arm in {"B7", "A5"} else self.quantum(angles)
        return self.classifier(pooled)


