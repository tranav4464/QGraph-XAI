# Phase 5: Graph/GNN design and direct controls

**Status:** Implementation prepared; comparative training pending Phase 4 baseline completion. The locked test images have not been used.

## Abstract connection

The assigned abstract's "region-adjacency graph" is operationalized as a **49-node, within-image spatial feature grid** from the fused 7Ã—7 CNN maps. Nodes are feature regions, not annotated lesion patches. A fixed four-neighbour lattice connects adjacent regions. This geometric edge rule must be evaluated against non-graph controls before any relational-reasoning benefit is claimed.

## Current implementation and real-image checks

[The model source](qgraph_xai/models.py) projects EfficientNetB3's 1,536-channel and ResNet50's 2,048-channel final maps to 64 channels each, concatenates and fuses them, then flattens 7Ã—7 positions in row-major order. The 49Ã—49 adjacency includes 49 self-loops and 168 directed off-diagonal neighbour entries. Symmetric degree normalization is `D^-1/2 A D^-1/2`. Two width-64 residual GCN blocks apply normalized aggregation, shared linear maps, ReLU, LayerNorm, dropout, and graph mean pooling.

[The graph inspection figure](figures/graph_construction.png) and its [PDF](figures/graph_construction.pdf) are generated from the implemented adjacency by [the figure script](figures/generate_method_figures.py), not a separately drawn idealization. They show the 7Ã—7 lattice and the 49Ã—49 normalized matrix.

[The train-only real-image check](results/raw/phase4_real_train_check_batch4.json) passed B6 at physical batch 4 in both frozen-backbone Stage A and partially unfrozen Stage B. Both CNN feature maps were 7Ã—7, both received finite nonzero final-loss gradients, and the output had eight logits per image. The recorded Stage B one-batch forward/backward time was 0.1118 s and peak CUDA allocation ~1.26 GB; this is a feasibility sample, not an epoch forecast.

[The A1 identity-edge check](runs/phase56_ablation_real_train_check.json) also passed both stages on real training images at batch 4, including final-loss gradients to both maps and the circuit. It verifies that the edge ablation is executable; its contribution remains unknown until trained comparisons.

## Direct contrasts still required

- B3: dual-backbone fusion followed by global mean pooling.
- B4: two spatial 3Ã—3 convolution blocks on the same fused map.
- B5: shared per-node MLP without edges.
- B6: the primary GCN.
- A1: identical GCN code with only self-loops, testing the effect of neighbour messages.

All comparisons use the same locked manifests, augmentation, stages, seeds, head-LR search budget, validation selection, and one-time later test evaluation. Report parameter counts and runtime as well as macro-F1. A graph gain over B5 alone could reflect convolution-like spatial smoothing; B4 is an essential spatial control. A null or negative result is reportable.

The real-image batch-four check measured equal total and trainable parameter counts for B5 and B6: **34,451,120 total / 246,856 Stage A / 15,804,488 Stage B** each. This makes B5 a precise parameter-count control for the fixed GCN, although their operations and receptive fields still differ. B4 has 34,516,656 total parameters. These are module counts from the executable model, not estimates from a paper.

**Gate:** HOLD until B3â€“B6 and A1 have validation logs/checkpoints under the common protocol, selected controls are frozen, and any edge-effect claim has a direct estimate.


