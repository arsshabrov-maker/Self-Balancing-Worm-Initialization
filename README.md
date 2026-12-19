# Self-Balancing Worm Initialization (`Minority-Side Per Row`)

An anti-clustering neural weight initialization algorithm that eliminates early neuron center-of-mass bias by generating each neuron's weight vector as a sequential 1D process conditioned on its running mean.

## How It Works

Standard pseudo-random generators (`Kaiming`, `Xavier`) frequently produce clusters of same-sign weights within individual neurons on finite dimensions, causing early saturation or dead units.

**`Worm Minority-Side Per Row`** initializes each neuron (row $i$ of weight matrix $W \in \mathbb{R}^{\text{out} \times \text{in}}$) step-by-step:
1. Sample step magnitude $m_k = |z_k| + \epsilon$, $z_k \sim \mathcal{N}(0, 1)$.
2. Compute the running mean $\mu_{k-1} = \frac{1}{k}\sum_{j=0}^{k-1} w_{i,j}$ of previously generated weights in that neuron.
3. Count how many prior weights lie above ($N_{\text{above}}$) vs. below ($N_{\text{below}}$) $\mu_{k-1}$.
4. Place the next weight $w_{i,k} = \mu_{k-1} + s_k \cdot m_k$ strictly on the **minority side** ($s_k = +1$ if $N_{\text{above}} < N_{\text{below}}$, else $-1$), followed by variance scaling to match $\sqrt{2 / (n_{\text{in}} + n_{\text{out}})}$.

## Benchmark Results (3 Random Seeds)

### 1. Deep MLP Benchmarks (Where Per-Neuron Balance Excels)

| Initialization Method | `FULL SCAN` (Logic) | `Maze 15×15` (Pathfinding) | `Nested Spirals` (Geometry) |
| :--- | :---: | :---: | :---: |
| Standard Kaiming Normal | `29.33% ± 7.68%` | — | `94.94% ± 0.31%` |
| Standard Xavier Normal | `37.72% ± 9.82%` | `45.08% ± 0.31%` | **`95.00% ± 0.14%`** |
| Orthogonal Isometry | `41.39% ± 11.88%` | `46.83% ± 1.76%` | `94.56% ± 0.28%` |
| **Worm Minority-Side Per Row (Ours)** | **`46.28% ± 5.04%`** | **`47.58% ± 1.36%`** | `94.72% ± 0.39%` |

### 2. Scope Limitation: Transformer $Q/K/V$ Projections (`Multi-Hop Logic Chains`)
* `Xavier Normal`: `55.15% ± 22.41%`
* `Orthogonal Isometry`: `39.62% ± 1.72%`
* `Worm Minority-Side Per Row`: `39.47% ± 1.44%`
*(Note: Like orthogonal initialization, strict per-row centering constrains inner-product variance in $Q \cdot K^T$ attention maps; thus, Worm Initialization is specifically recommended for MLP layers and FFN blocks).*

## Quick Start

```bash
pip install -r requirements.txt
python worm_init_benchmark.py
```
