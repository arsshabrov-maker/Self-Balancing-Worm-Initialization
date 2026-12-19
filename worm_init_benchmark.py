import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'=== SELF-BALANCING WORM INITIALIZATION BENCHMARK | {device} ===')

def generate_minority_worm(length: int, rng: np.random.RandomState) -> np.ndarray:
    """Generates a 1D sequence that continuously balances counts above and below its running mean."""
    raw_mag = np.abs(rng.randn(length)).astype(np.float32) + 0.05
    seq = np.zeros(length, dtype=np.float32)
    seq[0] = raw_mag[0] * (1.0 if rng.rand() < 0.5 else -1.0)
    running_sum = float(seq[0])

    for k in range(1, length):
        mean_prev = running_sum / k
        prev_slice = seq[:k]
        n_above = int((prev_slice > mean_prev).sum())
        n_below = int((prev_slice < mean_prev).sum())
        if n_above < n_below:
            side = 1.0
        elif n_below < n_above:
            side = -1.0
        else:
            side = 1.0 if rng.rand() < 0.5 else -1.0

        val = mean_prev + side * raw_mag[k]
        seq[k] = val
        running_sum += float(val)
    return seq

def init_worm_minority_per_row_(tensor: torch.Tensor, rng: np.random.RandomState) -> torch.Tensor:
    """In-place PyTorch initializer applying an independent Minority-Side Worm to each output neuron."""
    out_f, in_f = tensor.shape
    target_std = math.sqrt(2.0 / (in_f + out_f))
    W = np.stack([generate_minority_worm(in_f, rng) for _ in range(out_f)], axis=0)
    W = (W - W.mean()) / (W.std() + 1e-6) * target_std
    with torch.no_grad():
        tensor.copy_(torch.tensor(W, dtype=tensor.dtype, device=tensor.device))
    return tensor

def make_scan_data(n_train: int = 2400, n_test: int = 600, seed: int = 42):
    rng = np.random.RandomState(seed)

    def gen(is_test):
        if is_test:
            a, t, m, c = 2, rng.randint(3, 5), rng.randint(1, 3), rng.randint(0, 2)
        else:
            if rng.rand() < 0.75:
                a, t, m, c = rng.randint(0, 2), rng.randint(3, 5), rng.randint(0, 3), rng.randint(0, 2)
            else:
                a, t, m, c = 2, rng.randint(3, 5), 0, 0
        toks = [a, t, 5 + m if m > 0 else 0, 7 if c else 0]
        v = np.zeros(32, dtype=np.float32)
        for i, tk in enumerate(toks):
            v[i * 8 + tk] = 1.0
        return v, (a * 4 + (t - 3) * 2 + (m + c) % 2) % 12

    X_tr, y_tr = zip(*[gen(False) for _ in range(n_train)])
    X_te, y_te = zip(*[gen(True) for _ in range(n_test)])
    return (
        torch.tensor(np.array(X_tr), device=device),
        torch.tensor(np.array(y_tr), dtype=torch.long, device=device),
        torch.tensor(np.array(X_te), device=device),
        torch.tensor(np.array(y_te), dtype=torch.long, device=device),
        32,
        12,
    )

def make_maze_15x15(n_samples: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    G = 15
    X_list, y_list = [], []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while len(X_list) < n_samples:
        grid = (rng.rand(G, G) < 0.28).astype(np.float32)
        sr, sc = rng.randint(0, G), rng.randint(0, G)
        gr, gc = rng.randint(0, G), rng.randint(0, G)
        if abs(sr - gr) + abs(sc - gc) < 8:
            continue
        grid[sr, sc], grid[gr, gc] = 0.0, 0.0
        dist = np.full((G, G), 999, dtype=np.int32)
        dist[gr, gc] = 0
        q = [(gr, gc)]
        for r, c in q:
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < G and 0 <= nc < G and grid[nr, nc] == 0.0 and dist[nr, nc] > dist[r, c] + 1:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        if 10 <= dist[sr, sc] < 999:
            best_d, best_dir = dist[sr, sc], -1
            for d_idx, (dr, dc) in enumerate(dirs):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < G and 0 <= nc < G and dist[nr, nc] < best_d:
                    best_d, best_dir = dist[nr, nc], d_idx
            if best_dir != -1:
                pos = np.zeros((G, G), dtype=np.float32)
                pos[sr, sc], pos[gr, gc] = 1.0, -1.0
                X_list.append(np.concatenate([grid.flatten(), pos.flatten()]))
                y_list.append(best_dir)
    X = torch.tensor(np.array(X_list), device=device)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=device)
    sp = int(0.8 * n_samples)
    return X[:sp], y[:sp], X[sp:], y[sp:], G * G * 2, 4

def apply_init(model: nn.Sequential, mode: str, seed: int):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    for m in model:
        if isinstance(m, nn.Linear):
            if mode == 'xavier':
                nn.init.xavier_normal_(m.weight)
            elif mode == 'orthogonal':
                nn.init.orthogonal_(m.weight, gain=1.0)
            elif mode == 'worm_minority_row':
                init_worm_minority_per_row_(m.weight, rng)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

if __name__ == '__main__':
    MODES = [
        ('0. Standard Xavier Normal', 'xavier'),
        ('1. Orthogonal Isometry', 'orthogonal'),
        ('2. Worm Minority-Side Per Row (Ours)', 'worm_minority_row'),
    ]
    TASKS = [
        ('FULL SCAN (Compositional Logic)', make_scan_data, 64, 35),
        ('Maze 15x15 (2D Spatial Pathfinding)', make_maze_15x15, 96, 30),
    ]
    SEEDS = (42, 123, 2026)

    for task_name, data_fn, hid, epochs in TASKS:
        print('\n' + '=' * 84)
        print(task_name)
        print('-' * 84)
        res = {lb: [] for lb, _ in MODES}
        for sd in SEEDS:
            X_tr, y_tr, X_te, y_te, in_d, out_d = data_fn(seed=sd)
            for lb, mode in MODES:
                net = nn.Sequential(
                    nn.Linear(in_d, hid), nn.GELU(),
                    nn.Linear(hid, hid), nn.GELU(),
                    nn.Linear(hid, out_d),
                ).to(device)
                apply_init(net, mode, sd)
                opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
                best = 0.0
                for _ in range(epochs):
                    net.train()
                    perm = torch.randperm(len(X_tr), device=device)
                    for b in range(0, len(X_tr), 128):
                        idx = perm[b : b + 128]
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[idx]), y_tr[idx]).backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                res[lb].append(best)
        for lb, _ in MODES:
            print(f"{lb:<42} | Test Acc: {np.mean(res[lb]):5.2f}% ± {np.std(res[lb]):4.2f}%")
    print('=' * 84)
