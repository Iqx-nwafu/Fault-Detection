"""morl_irrigation_dmoqn.py

Dynamic wheel-irrigation scheduling via Multi-Objective Reinforcement Learning (MORL).

This script is designed to be a drop-in companion to your existing NSGA-II workflow.
It reuses the same hydraulic evaluator interface and the same hard constraint:
    pressure_head(node) >= Hmin   for every opened lateral

Key design choices aligned to your NSGA objectives/rules:
- Decision horizon: 30 steps (30 irrigation groups).
- Each step opens a group of 4 laterals = 2 field nodes × (L,R) laterals.
- No repetition: every field node is used exactly once (therefore every lateral is used exactly once).
- Pair completion (NSGA pair_split_penalty) is satisfied by construction (always open L/R together).

MORL objective / reward:
- Two objectives: minimize surplus-head variance and surplus-head mean over ALL 120 laterals.
- We define a *vector reward* r_t in R^2 as the negative incremental change of
  (Var(surplus_all_so_far), Mean(surplus_all_so_far)).
  Summing rewards across the episode telescopes to (-Var_final, -Mean_final).

Algorithms implemented:
1) DMOQN (Deep Multi-Objective Q-Network):
   - Q(s,a,w) outputs a 2D Q-vector; action selection uses preference weights w (scalarization).
   - Universal MORL: w is part of the network input; during training, w is sampled.

2) Multi-objective policy gradient (A2C-style, preference-conditioned):
   - A policy scores feasible actions; learning maximizes scalarized return w·G.

Dynamic scenario (optional):
- To model time-varying operating conditions, each step draws a scenario index that changes source head H0.
  The scenario index is part of the observation, so the policy can adapt online.

Dependencies:
- numpy
- torch
- Your existing tree_evaluator.py (same interface as used in NSGA.py)
- Nodes.xlsx, Pipes.xlsx

Quick start (example):
  python morl_irrigation_dmoqn.py train_dmoqn \
    --nodes Nodes.xlsx --pipes Pipes.xlsx --root J0 --H0 25.0 --Hmin 11.59 \
    --q_lateral 0.012 --out runs/dmoqn

  python morl_irrigation_dmoqn.py evaluate \
    --nodes Nodes.xlsx --pipes Pipes.xlsx --root J0 --H0 25.0 --Hmin 11.59 \
    --q_lateral 0.012 --model runs/dmoqn/best_model.pt --out runs/dmoqn_eval

Notes
- If your evaluator is expensive, you may prefer --precompute 1 to precompute all (node-pair) groups
  per scenario, because the action space is limited to C(60,2)=1770 candidate groups.

Authoring note:
- This file is self-contained except for tree_evaluator.py and the input spreadsheets.
"""

from __future__ import annotations
import json
import argparse
import csv
import random
import time
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:  # pragma: no cover
    raise ImportError(
        "PyTorch is required. Install with: pip install torch\n"
        f"Original error: {e}"
    )

# === Reuse your existing fast hydraulic evaluator interface (same as NSGA.py) ===
try:
    from tree_evaluator import (
        TreeHydraulicEvaluator,
        load_nodes_xlsx,
        load_pipes_xlsx,
        is_field_node_id,
        build_lateral_ids_for_field_nodes,
    )
except Exception as e:  # pragma: no cover
    raise ImportError(
        "tree_evaluator.py with the expected interface is required (same as your NSGA.py).\n"
        "Make sure tree_evaluator.py is in the same folder or on PYTHONPATH.\n"
        f"Original error: {e}"
    )


# =========================
# Utilities
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str | Path) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_dominated(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if b dominates a for minimization objectives."""
    return np.all(b <= a) and np.any(b < a)




def pareto_front_indices_2d(values: np.ndarray) -> np.ndarray:
    """Return indices of Pareto-nondominated points (minimization) for 2D objectives.

    values: shape (N,2) where columns are [var, mean] and both are minimized.
    """
    if values.size == 0:
        return np.asarray([], dtype=np.int64)
    n = values.shape[0]
    keep: list[int] = []
    for i in range(n):
        a = values[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            b = values[j]
            if np.all(b <= a) and np.any(b < a):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def hypervolume_2d_min(values: np.ndarray, ref: tuple[float, float]) -> float:
    """2D hypervolume for minimization objectives.

    Computes dominated area between the Pareto front points and the reference point (ref),
    assuming ref is *worse* (larger) than all points in both coordinates.
    """
    if values.size == 0:
        return 0.0

    # Keep only finite points
    m = np.isfinite(values).all(axis=1)
    values = values[m]
    if values.size == 0:
        return 0.0

    idx = pareto_front_indices_2d(values)
    front = values[idx]
    if front.size == 0:
        return 0.0

    # Sort by x (var) ascending; for a proper Pareto front in minimization, y should be non-increasing.
    order = np.argsort(front[:, 0], kind="mergesort")
    front = front[order]

    ref_x, ref_y = float(ref[0]), float(ref[1])
    hv = 0.0
    cur_y = ref_y

    for x, y in front:
        x = float(x)
        y = float(y)
        if y < cur_y:
            width = max(0.0, ref_x - x)
            height = cur_y - y
            hv += width * height
            cur_y = y

    return float(hv)


def make_weight_grid_line(n: int) -> np.ndarray:
    """Line grid on simplex for 2 objectives: w_var in [0,1], w_mean=1-w_var."""
    n = int(n)
    if n < 2:
        raise ValueError("eval_grid must be >= 2")
    w_var = np.linspace(0.0, 1.0, n, dtype=np.float32)
    w_mean = 1.0 - w_var
    ws = np.stack([w_var, w_mean], axis=1)
    # Normalize defensively
    ws = ws / np.maximum(1e-12, ws.sum(axis=1, keepdims=True))
    return ws
# =========================
# Configs
# =========================

@dataclass(frozen=True)
class EnvConfig:
    group_size: int = 4
    n_groups: int = 30

    q_lateral: float = 0.012

    # Source head (H0) handling
    # - discrete: pick from scenario_rel grid points (legacy behavior but still uses scalar h0_rel input)
    # - continuous: sample h0_rel ~ Uniform[h0_rel_min, h0_rel_max] each step
    #
    # IMPORTANT:
    # We still keep a discrete grid (scenario_rel) to precompute hydraulic outcomes and use
    # fast interpolation in h0_rel for masking/reward.
    scenario_k: int = 3
    scenario_rel: Tuple[float, ...] = (0.95, 1.00, 1.05)

    h0_mode: str = "discrete"  # "discrete" | "continuous"
    h0_rel_min: float = 0.8
    h0_rel_max: float = 1.2

    # Fault + re-optimization
    # One fault per episode; fault node is sampled from remaining (not-yet-irrigated) field nodes at the fault time.
    fault_enable: bool = False
    allow_last_single: bool = True     # option A: if only one reachable node remains, allow a solo irrigation group
    use_anchor_pairing: bool = True    # anchor+partner symmetry breaking (anchor = smallest remaining node index)

    # Constraint handling
    infeasible_penalty: float = 50.0  # applied to both objectives (negative reward)

@dataclass(frozen=True)
class DMOQNConfig:
    # RL core
    gamma: float = 0.99
    buffer_size: int = 200_000
    batch_size: int = 128
    learning_rate: float = 2e-4
    target_update_interval: int = 1000
    train_after_steps: int = 5_000
    train_every: int = 4
    grad_clip: float = 5.0

    # Exploration
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 150_000

    # Preference weights w sampling: Dirichlet(alpha_var, alpha_mean)
    # To reflect NSGA priority (variance > mean), default alpha=(3,2).
    pref_alpha_var: float = 3.0
    pref_alpha_mean: float = 2.0

    # Network
    node_emb_dim: int = 32
    hidden_dim: int = 256

    # Reward normalization (stabilizes multi-objective scales)
    reward_norm: bool = True
    reward_norm_eps: float = 1e-6

    # Training length
    total_env_steps: int = 400_000
    eval_every_steps: int = 20_000
    eval_episodes: int = 200


@dataclass(frozen=True)
class PGConfig:
    gamma: float = 0.99
    learning_rate: float = 2e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    grad_clip: float = 5.0

    pref_alpha_var: float = 3.0
    pref_alpha_mean: float = 2.0

    node_emb_dim: int = 32
    hidden_dim: int = 256

    episodes: int = 50_000
    eval_every: int = 2000
    eval_episodes: int = 200


# =========================
# Action space construction
# =========================


def build_base_nodes_and_pairs(nodes: Dict[str, object]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Return base field nodes (length=60) and all unordered pairs arrays (i_idx, j_idx) length=1770."""
    field_nodes = [nid for nid in nodes.keys() if is_field_node_id(nid)]
    field_nodes = sorted(field_nodes)
    if len(field_nodes) * 2 != 120:
        # Your data convention is 60 field nodes x 2 laterals = 120.
        # If your dataset differs, adjust the action construction accordingly.
        raise ValueError(
            f"Expect 60 field nodes (120 laterals) but got {len(field_nodes)} field nodes. "
            "If your dataset is different, update build_base_nodes_and_pairs()."
        )

    pairs_i: List[int] = []
    pairs_j: List[int] = []
    n = len(field_nodes)
    for i in range(n):
        for j in range(i + 1, n):
            pairs_i.append(i)
            pairs_j.append(j)

    return field_nodes, np.asarray(pairs_i, dtype=np.int64), np.asarray(pairs_j, dtype=np.int64)


def pair_to_group_laterals(base_nodes: List[str], i: int, j: int) -> List[str]:
    """Action (i,j) -> 4 laterals (i_L,i_R,j_L,j_R)."""
    b1 = base_nodes[i]
    b2 = base_nodes[j]
    return [f"{b1}_L", f"{b1}_R", f"{b2}_L", f"{b2}_R"]



def build_actions_with_solo(
    base_nodes: List[str],
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extend pair actions with optional solo actions (u,u).

    Returns:
        act_i, act_j: arrays of length n_actions
        n_pairs: number of original pair actions (solo actions start at offset n_pairs)
    """
    n_pairs = int(len(pairs_i))
    n_nodes = int(len(base_nodes))
    solo_i = np.arange(n_nodes, dtype=np.int64)
    solo_j = np.arange(n_nodes, dtype=np.int64)
    act_i = np.concatenate([pairs_i.astype(np.int64), solo_i], axis=0)
    act_j = np.concatenate([pairs_j.astype(np.int64), solo_j], axis=0)
    return act_i, act_j, n_pairs


def _edge_endpoints(e: object) -> Optional[Tuple[str, str]]:
    """Best-effort extraction of (u,v) endpoints from an edge record.

    Supports tuple/list, dict with common keys, or objects with common attributes.
    """
    # tuple/list
    if isinstance(e, (tuple, list)) and len(e) >= 2:
        return str(e[0]), str(e[1])

    # dict
    if isinstance(e, dict):
        key_pairs = [
            ("start", "end"),
            ("from", "to"),
            ("u", "v"),
            ("n1", "n2"),
            ("node1", "node2"),
            ("a", "b"),
        ]
        for k1, k2 in key_pairs:
            if k1 in e and k2 in e:
                return str(e[k1]), str(e[k2])

    # object attributes
    key_pairs = [
        ("start", "end"),
        ("from_", "to"),
        ("u", "v"),
        ("n1", "n2"),
        ("node1", "node2"),
    ]
    for k1, k2 in key_pairs:
        if hasattr(e, k1) and hasattr(e, k2):
            return str(getattr(e, k1)), str(getattr(e, k2))

    return None


def compute_field_descendants_mask(
    nodes: Dict[str, object],
    edges: object,
    root: str,
    base_nodes: List[str],
) -> np.ndarray:
    """Compute descendants mask for each field node index based on a rooted tree.

    Returns:
        desc_mask: (n_field, n_field) boolean array, where desc_mask[i, j]=True if base node j
                   is in the subtree of base node i (including i itself).

    Notes:
        - We construct an undirected adjacency from `edges`, then BFS from `root` to define parent/child.
        - Any nodes unreachable from root are ignored.
        - Descendants are restricted to base field nodes only.
    """
    # edges may be a list, or (list, meta) tuple, or dict
    edge_list = edges
    if isinstance(edges, tuple) and len(edges) >= 1:
        edge_list = edges[0]
    if isinstance(edges, dict) and "edges" in edges:
        edge_list = edges["edges"]

    if not isinstance(edge_list, (list, tuple)):
        # unknown structure; fallback to empty adjacency (no isolation propagation)
        n = len(base_nodes)
        dm = np.zeros((n, n), dtype=np.bool_)
        np.fill_diagonal(dm, True)
        return dm

    adj: Dict[str, List[str]] = {nid: [] for nid in nodes.keys()}
    for e in edge_list:
        uv = _edge_endpoints(e)
        if uv is None:
            continue
        u, v = uv
        if u not in adj:
            adj[u] = []
        if v not in adj:
            adj[v] = []
        adj[u].append(v)
        adj[v].append(u)

    if root not in adj:
        raise ValueError(f"Root node {root!r} not found in edges/nodes.")

    # BFS to orient the tree
    parent: Dict[str, Optional[str]] = {root: None}
    children: Dict[str, List[str]] = {nid: [] for nid in adj.keys()}
    q: List[str] = [root]
    while q:
        u = q.pop(0)
        for v in adj.get(u, []):
            if v in parent:
                continue
            parent[v] = u
            children[u].append(v)
            q.append(v)

    base_set = set(base_nodes)
    base_to_idx = {nid: i for i, nid in enumerate(base_nodes)}
    n_field = len(base_nodes)
    desc_mask = np.zeros((n_field, n_field), dtype=np.bool_)

    sys.setrecursionlimit(max(2000, sys.getrecursionlimit()))

    def collect(u: str) -> List[int]:
        acc: List[int] = []
        if u in base_set:
            acc.append(base_to_idx[u])
        for c in children.get(u, []):
            acc.extend(collect(c))
        return acc

    for nid in base_nodes:
        idx = base_to_idx[nid]
        desc = collect(nid)
        if desc:
            desc_mask[idx, np.asarray(desc, dtype=np.int64)] = True
        else:
            desc_mask[idx, idx] = True

    return desc_mask


# =========================
# Precompute / cache hydraulic outcomes for all actions
# =========================


class GroupTable:
    """Caches group outcomes on a discrete H0 grid and supports fast interpolation.

    We precompute, for each grid point rel_k in scenario_rel and each action a, the lateral surpluses
    (pressure_head - Hmin) and feasibility.

    Actions include:
      - pair actions (i,j), i<j: opens 4 laterals (i_L,i_R,j_L,j_R)
      - solo actions (u,u): opens 2 laterals (u_L,u_R); the remaining two slots are filled with +inf
        to keep tensor shapes uniform (K, n_actions, 4) and make min-surplus logic correct.

    Stored arrays:
      - surpluses: shape (K, n_actions, 4)
      - min_sur : shape (K, n_actions)   (min over the relevant laterals)
      - feasible: shape (K, n_actions)   (min_sur >= 0) [kept for convenience]
    """

    def __init__(
        self,
        evaluator: TreeHydraulicEvaluator,
        base_nodes: List[str],
        lateral_to_node: Dict[str, str],
        act_i: np.ndarray,
        act_j: np.ndarray,
        n_pairs: int,
        H0_base: float,
        Hmin: float,
        q_lateral: float,
        scenario_rel: List[float],
    ) -> None:
        self.evaluator = evaluator
        self.base_nodes = base_nodes
        self.lateral_to_node = lateral_to_node
        self.act_i = np.asarray(act_i, dtype=np.int64)
        self.act_j = np.asarray(act_j, dtype=np.int64)
        self.n_pairs = int(n_pairs)
        self.n_actions = int(len(self.act_i))
        self.solo_offset = int(n_pairs)

        self.H0_base = float(H0_base)
        self.Hmin = float(Hmin)
        self.q_lateral = float(q_lateral)
        self.scenario_rel = np.asarray([float(x) for x in scenario_rel], dtype=np.float32)
        self.K = int(len(self.scenario_rel))
        if self.K < 2:
            raise ValueError("scenario_rel must have at least 2 points for interpolation")

        self.surpluses = np.zeros((self.K, self.n_actions, 4), dtype=np.float32)
        self.min_sur = np.zeros((self.K, self.n_actions), dtype=np.float32)
        self.feasible = np.zeros((self.K, self.n_actions), dtype=np.bool_)

    def _set_evaluator_H0(self, H0: float) -> None:
        # evaluator used in NSGA/your pipeline usually exposes H0 as an attribute
        if hasattr(self.evaluator, "H0"):
            setattr(self.evaluator, "H0", float(H0))

    def precompute(self, verbose: bool = True) -> None:
        t0 = time.perf_counter()
        old_H0 = getattr(self.evaluator, "H0", None)

        inf = float("inf")

        for k, rel in enumerate(self.scenario_rel.tolist()):
            H0k = self.H0_base * float(rel)
            self._set_evaluator_H0(H0k)

            if verbose:
                print(f"[Precompute] scenario {k}/{self.K-1}: H0={H0k:.6g} (rel={rel:.3f})")

            for a in range(self.n_actions):
                i = int(self.act_i[a])
                j = int(self.act_j[a])

                if i == j:
                    # solo
                    b = self.base_nodes[i]
                    group = [f"{b}_L", f"{b}_R"]
                else:
                    group = pair_to_group_laterals(self.base_nodes, i, j)

                res = self.evaluator.evaluate_group(
                    group, lateral_to_node=self.lateral_to_node, q_lateral=self.q_lateral
                )

                sur: List[float] = []
                for lat in group:
                    nid = self.lateral_to_node[lat]
                    p = res.pressures[nid]
                    sur.append(float(p - self.Hmin))

                if i == j:
                    sur4 = np.asarray([sur[0], sur[1], inf, inf], dtype=np.float32)
                else:
                    sur4 = np.asarray(sur, dtype=np.float32)  # length 4

                self.surpluses[k, a, :] = sur4
                ms = float(np.min(sur4))
                self.min_sur[k, a] = ms
                self.feasible[k, a] = (ms >= 0.0)

        # restore
        if old_H0 is not None:
            self._set_evaluator_H0(float(old_H0))

        elapsed = time.perf_counter() - t0
        if verbose:
            print(f"[Precompute] done. elapsed={elapsed:.2f}s")

    def _interp_bracket(self, rel: float) -> Tuple[int, int, float]:
        """Return (k0,k1,alpha) such that rel ≈ (1-alpha)*rel[k0] + alpha*rel[k1]."""
        x = float(rel)
        if x <= float(self.scenario_rel[0]):
            return 0, 0, 0.0
        if x >= float(self.scenario_rel[-1]):
            k = self.K - 1
            return k, k, 0.0

        # find right bracket
        k1 = int(np.searchsorted(self.scenario_rel, x, side="right"))
        k0 = k1 - 1
        x0 = float(self.scenario_rel[k0])
        x1 = float(self.scenario_rel[k1])
        alpha = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return k0, k1, alpha

    def surpluses_for_rel(self, rel: float, a: int) -> np.ndarray:
        k0, k1, alpha = self._interp_bracket(rel)
        if k0 == k1:
            return self.surpluses[k0, a, :].copy()
        return (1.0 - alpha) * self.surpluses[k0, a, :] + alpha * self.surpluses[k1, a, :]

    def min_sur_for_rel(self, rel: float, a: int) -> float:
        k0, k1, alpha = self._interp_bracket(rel)
        if k0 == k1:
            return float(self.min_sur[k0, a])
        return float((1.0 - alpha) * self.min_sur[k0, a] + alpha * self.min_sur[k1, a])

    def is_feasible(self, rel: float, a: int) -> bool:
        return self.min_sur_for_rel(rel, a) >= 0.0

    def feasible_mask(self, rel: float) -> np.ndarray:
        """Feasible-by-hydraulics mask (n_actions,) for a given rel."""
        k0, k1, alpha = self._interp_bracket(rel)
        if k0 == k1:
            return (self.min_sur[k0, :] >= 0.0)
        ms = (1.0 - alpha) * self.min_sur[k0, :] + alpha * self.min_sur[k1, :]
        return (ms >= 0.0)


class IrrigationSchedulingEnv:
    """Dynamic scheduling environment with single random fault + topology re-optimization.

    Core mechanics (kept compatible with your original script defaults):
      - Field nodes: 60 base nodes (each opens L/R laterals together).
      - Per step, choose an action:
          * pair (i,j): irrigate two nodes -> 4 laterals
          * solo (u,u): irrigate one node -> 2 laterals (only allowed when exactly one reachable node remains)
      - No repetition: each reachable node can be irrigated at most once.

    Added mechanics:
      - One random fault per episode (optional):
          * A fault time step t_fault is sampled.
          * At the fault time, a fault node is sampled uniformly from the not-yet-irrigated reachable nodes.
          * The fault node's subtree (descendants_mask) is isolated and removed from the remaining set.
      - Anchor+partner symmetry breaking (optional):
          * Anchor = smallest remaining node index.
          * Allowed pair actions must include the anchor.
    """

    def __init__(
        self,
        base_nodes: List[str],
        act_i: np.ndarray,
        act_j: np.ndarray,
        n_pairs: int,
        group_table: GroupTable,
        descendants_mask: Optional[np.ndarray],
        cfg: EnvConfig,
        rng: np.random.Generator,
    ) -> None:
        self.base_nodes = base_nodes
        self.act_i = np.asarray(act_i, dtype=np.int64)
        self.act_j = np.asarray(act_j, dtype=np.int64)
        self.n_pairs = int(n_pairs)
        self.n_actions = int(len(self.act_i))
        self.solo_offset = int(n_pairs)
        self.group_table = group_table
        self.descendants_mask = descendants_mask  # (n_nodes, n_nodes) or None
        self.cfg = cfg
        self.rng = rng

        self.n_nodes = len(base_nodes)
        self.K = group_table.K

        # Precompute anchor->candidate pair action indices (including anchor)
        self.anchor_pair_actions: List[np.ndarray] = []
        for a_idx in range(self.n_nodes):
            m = (self.act_i[: self.n_pairs] == a_idx) | (self.act_j[: self.n_pairs] == a_idx)
            self.anchor_pair_actions.append(np.nonzero(m)[0].astype(np.int64))

        # episode state
        self.t = 0
        self.remaining = np.ones(self.n_nodes, dtype=np.bool_)
        self.surpluses_all: List[float] = []
        self.prev_mean = 0.0
        self.prev_var = 0.0
        self.h0_rel = 1.0

        # fault state
        self.faulted = False
        self.fault_step = -1
        self.fault_node = -1
        self.isolated = np.zeros(self.n_nodes, dtype=np.bool_)
        self.isolated_count = 0
        self.served_count = 0

    def _sample_rel(self) -> float:
        if self.cfg.h0_mode == "continuous":
            lo = float(self.cfg.h0_rel_min)
            hi = float(self.cfg.h0_rel_max)
            if not (hi > lo):
                raise ValueError("h0_rel_max must be > h0_rel_min")
            return float(self.rng.uniform(lo, hi))
        # discrete: sample from the grid
        k = int(self.rng.integers(0, self.K))
        return float(self.group_table.scenario_rel[k])

    def _objective_stats(self) -> Tuple[float, float]:
        """Return (var, mean) of all surpluses served so far."""
        if not self.surpluses_all:
            return 0.0, 0.0
        x = np.asarray(self.surpluses_all, dtype=np.float64)
        return float(np.var(x)), float(np.mean(x))

    def _obs(self) -> Dict[str, np.ndarray | int | float]:
        return {
            "mask": self.remaining.astype(np.float32),
            "t": int(self.t),
            "h0_rel": float(self.h0_rel),
            "faulted": 1 if self.faulted else 0,
        }

    def _maybe_inject_fault_before_decision(self) -> None:
        """Inject the fault if scheduled at the current decision step (t) and not yet injected."""
        if not self.cfg.fault_enable:
            return
        if self.faulted:
            return
        if self.fault_step < 0:
            return
        if self.t != self.fault_step:
            return

        cand = np.nonzero(self.remaining)[0]
        if cand.size == 0:
            # nothing to fault
            self.faulted = True
            self.fault_node = -1
            return

        fn = int(self.rng.choice(cand))
        self.faulted = True
        self.fault_node = fn

        if self.descendants_mask is None:
            iso = np.zeros_like(self.remaining)
            iso[fn] = True
        else:
            iso = self.descendants_mask[fn].copy()

        # Only isolate nodes that are still remaining (not yet served)
        iso = iso & self.remaining
        self.remaining[iso] = False
        self.isolated[iso] = True
        self.isolated_count += int(np.sum(iso))

    def reset(self) -> Dict[str, np.ndarray | int | float]:
        self.t = 0
        self.remaining[:] = True
        self.surpluses_all = []
        self.prev_mean = 0.0
        self.prev_var = 0.0
        self.h0_rel = self._sample_rel()

        self.faulted = False
        self.fault_node = -1
        self.isolated[:] = False
        self.isolated_count = 0
        self.served_count = 0

        if self.cfg.fault_enable:
            # choose a fault time step (avoid t=0 to prevent "fault before first decision" corner cases)
            if self.cfg.n_groups >= 2:
                self.fault_step = int(self.rng.integers(1, self.cfg.n_groups))
            else:
                self.fault_step = 0
        else:
            self.fault_step = -1

        # Fault happens *before* the decision at step t_fault
        self._maybe_inject_fault_before_decision()

        return self._obs()

    def feasible_actions(self, rel: Optional[float] = None) -> np.ndarray:
        """Return indices of feasible actions under current remaining set and a given rel.

        This includes:
          - hydraulic feasibility (from GroupTable)
          - remaining-node feasibility
          - anchor constraint (if enabled)
          - solo constraint (only when exactly one remaining node exists and allow_last_single is True)
        """
        rel0 = float(self.h0_rel if rel is None else rel)

        rem = self.remaining
        rem_cnt = int(np.sum(rem))
        if rem_cnt <= 0:
            return np.zeros((0,), dtype=np.int64)

        feas_h = self.group_table.feasible_mask(rel0)  # (n_actions,)

        if rem_cnt == 1:
            if not self.cfg.allow_last_single:
                return np.zeros((0,), dtype=np.int64)
            u = int(np.nonzero(rem)[0][0])
            a = self.solo_offset + u
            if a < 0 or a >= self.n_actions:
                return np.zeros((0,), dtype=np.int64)
            if not feas_h[a]:
                return np.zeros((0,), dtype=np.int64)
            return np.asarray([a], dtype=np.int64)

        # rem_cnt >= 2
        if self.cfg.use_anchor_pairing:
            anchor = int(np.nonzero(rem)[0][0])
            cand = self.anchor_pair_actions[anchor]
            if cand.size == 0:
                return np.zeros((0,), dtype=np.int64)
            ii = self.act_i[cand]
            jj = self.act_j[cand]
            m = feas_h[cand] & rem[ii] & rem[jj]
            return cand[np.nonzero(m)[0]]

        # no anchor constraint: all pair actions allowed (exclude solo)
        ii = self.act_i[: self.n_pairs]
        jj = self.act_j[: self.n_pairs]
        m = feas_h[: self.n_pairs] & rem[ii] & rem[jj]
        return np.nonzero(m)[0].astype(np.int64)

    def step(self, action_idx: int) -> Tuple[Dict[str, np.ndarray | int | float], np.ndarray, bool, Dict]:
        """Take an action."""
        done = False
        info: Dict = {}

        a = int(action_idx)
        if a < 0 or a >= self.n_actions:
            r = np.asarray([-self.cfg.infeasible_penalty, -self.cfg.infeasible_penalty], dtype=np.float32)
            return self._obs(), r, True, {"reason": "action_oob"}

        i = int(self.act_i[a])
        j = int(self.act_j[a])

        rem_cnt = int(np.sum(self.remaining))
        if i == j:
            # solo is allowed only if it is the last remaining node
            if not (self.cfg.allow_last_single and rem_cnt == 1 and self.remaining[i]):
                r = np.asarray([-self.cfg.infeasible_penalty, -self.cfg.infeasible_penalty], dtype=np.float32)
                return self._obs(), r, True, {"reason": "invalid_solo"}
        else:
            if not (self.remaining[i] and self.remaining[j]):
                r = np.asarray([-self.cfg.infeasible_penalty, -self.cfg.infeasible_penalty], dtype=np.float32)
                return self._obs(), r, True, {"reason": "repeated_node"}

            if self.cfg.use_anchor_pairing:
                anchor = int(np.nonzero(self.remaining)[0][0])
                if not (i == anchor or j == anchor):
                    r = np.asarray([-self.cfg.infeasible_penalty, -self.cfg.infeasible_penalty], dtype=np.float32)
                    return self._obs(), r, True, {"reason": "violates_anchor"}

        rel = float(self.h0_rel)
        if not self.group_table.is_feasible(rel, a):
            r = np.asarray([-self.cfg.infeasible_penalty, -self.cfg.infeasible_penalty], dtype=np.float32)
            return self._obs(), r, True, {"reason": "hydraulic_infeasible"}

        # apply action: remove nodes
        self.remaining[i] = False
        if j != i:
            self.remaining[j] = False

        self.served_count += 1 if (i == j) else 2

        # add surpluses for this group (interpolated)
        sur4 = self.group_table.surpluses_for_rel(rel, a).tolist()
        if i == j:
            # only first 2 are meaningful
            self.surpluses_all.extend(sur4[:2])
        else:
            self.surpluses_all.extend(sur4)

        # compute reward as negative incremental change of (var, mean)
        var_new, mean_new = self._objective_stats()
        d_var = var_new - self.prev_var
        d_mean = mean_new - self.prev_mean
        self.prev_var, self.prev_mean = var_new, mean_new

        r_vec = np.asarray([-d_var, -d_mean], dtype=np.float32)

        # advance time
        self.t += 1

        # evolve H0 and inject fault for the *next* decision step (if any)
        if np.sum(self.remaining) <= 0:
            done = True
        elif self.t >= self.cfg.n_groups:
            done = True
        else:
            self.h0_rel = self._sample_rel()
            self._maybe_inject_fault_before_decision()
            if np.sum(self.remaining) <= 0:
                done = True

        info.update(
            {
                "var": var_new,
                "mean": mean_new,
                "d_var": d_var,
                "d_mean": d_mean,
                "action_nodes": (i, j),
                "h0_rel": rel,
                "fault_enable": bool(self.cfg.fault_enable),
                "faulted": bool(self.faulted),
                "fault_step": int(self.fault_step),
                "fault_node": int(self.fault_node),
                "served_nodes": int(self.served_count),
                "isolated_nodes": int(self.isolated_count),
                "remaining_nodes": int(np.sum(self.remaining)),
            }
        )
        return self._obs(), r_vec, done, info


class ReplayBuffer:
    def __init__(self, capacity: int, n_nodes: int) -> None:
        self.capacity = int(capacity)
        self.n_nodes = int(n_nodes)
        self.ptr = 0
        self.size = 0

        self.mask = np.zeros((capacity, n_nodes), dtype=np.float32)
        self.t = np.zeros((capacity,), dtype=np.int16)
        self.h0_rel = np.zeros((capacity,), dtype=np.float32)
        self.ai = np.zeros((capacity,), dtype=np.int16)
        self.aj = np.zeros((capacity,), dtype=np.int16)
        self.r = np.zeros((capacity, 2), dtype=np.float32)
        self.nmask = np.zeros((capacity, n_nodes), dtype=np.float32)
        self.nt = np.zeros((capacity,), dtype=np.int16)
        self.nh0_rel = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.w = np.zeros((capacity, 2), dtype=np.float32)

    def add(
        self,
        mask: np.ndarray,
        t: int,
        h0_rel: float,
        action_nodes: Tuple[int, int],
        r_vec: np.ndarray,
        nmask: np.ndarray,
        nt: int,
        nh0_rel: float,
        done: bool,
        w: np.ndarray,
    ) -> None:
        i = self.ptr
        self.mask[i] = mask
        self.t[i] = int(t)
        self.h0_rel[i] = float(h0_rel)
        self.ai[i] = int(action_nodes[0])
        self.aj[i] = int(action_nodes[1])
        self.r[i] = r_vec
        self.nmask[i] = nmask
        self.nt[i] = int(nt)
        self.nh0_rel[i] = float(nh0_rel)
        self.done[i] = 1.0 if done else 0.0
        self.w[i] = w

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return {
            "mask": self.mask[idx],
            "t": self.t[idx],
            "h0_rel": self.h0_rel[idx],
            "ai": self.ai[idx],
            "aj": self.aj[idx],
            "r": self.r[idx],
            "nmask": self.nmask[idx],
            "nt": self.nt[idx],
            "nh0_rel": self.nh0_rel[idx],
            "done": self.done[idx],
            "w": self.w[idx],
        }
class RunningNorm2:
    """Running normalization for 2D rewards."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.n = 0
        self.mean = np.zeros((2,), dtype=np.float64)
        self.m2 = np.zeros((2,), dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones((2,), dtype=np.float64)
        var = self.m2 / (self.n - 1)
        return np.sqrt(np.maximum(var, self.eps))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std()


# =========================
# Networks
# =========================


class MOQNetwork(nn.Module):
    """Preference-conditioned multi-objective Q network with *continuous* H0 input.

    Inputs:
      - mask: (B, n_nodes) in {0,1} float
      - t: (B,) step index
      - h0_rel: (B,) scalar source-head multiplier (e.g. 0.8~1.2)
      - action nodes (ai, aj): (B,)
      - w: (B,2) preference weights

    Output:
      - Qvec: (B,2)

    Action selection uses scalarization q = w·Qvec.
    """

    def __init__(self, n_nodes: int, node_emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.emb = nn.Embedding(self.n_nodes, node_emb_dim)

        # state features: raw mask (n_nodes) + aggregated embedding (node_emb_dim) + t_frac + h0_rel_scalar
        self.state_mlp = nn.Sequential(
            nn.Linear(self.n_nodes + node_emb_dim + 1 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # action features: (emb_i+emb_j, |emb_i-emb_j|) => 2*node_emb_dim
        self.action_mlp = nn.Sequential(
            nn.Linear(2 * node_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # joint + preference -> Qvec
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def encode_state(self, mask: torch.Tensor, t: torch.Tensor, h0_rel: torch.Tensor, T: int) -> torch.Tensor:
        B, n = mask.shape
        assert n == self.n_nodes

        idx = torch.arange(self.n_nodes, device=mask.device).unsqueeze(0).expand(B, -1)
        node_e = self.emb(idx)  # (B,n,emb)
        wmask = mask.unsqueeze(-1)  # (B,n,1)
        agg = (node_e * wmask).sum(dim=1)  # (B,emb)
        denom = wmask.sum(dim=1).clamp_min(1.0)
        agg = agg / denom

        t_frac = (t.float() / float(max(1, T - 1))).unsqueeze(-1)  # (B,1)

        # Normalize for typical range [0.8,1.2] -> [-1,1]
        h = ((h0_rel.float() - 1.0) / 0.2).clamp(-3.0, 3.0).unsqueeze(-1)  # (B,1)

        x = torch.cat([mask, agg, t_frac, h], dim=-1)
        return self.state_mlp(x)

    def encode_action(self, ai: torch.Tensor, aj: torch.Tensor) -> torch.Tensor:
        ei = self.emb(ai.long())
        ej = self.emb(aj.long())
        x = torch.cat([ei + ej, torch.abs(ei - ej)], dim=-1)
        return self.action_mlp(x)

    def forward(
        self,
        mask: torch.Tensor,
        t: torch.Tensor,
        h0_rel: torch.Tensor,
        ai: torch.Tensor,
        aj: torch.Tensor,
        w: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        s = self.encode_state(mask, t, h0_rel, T)
        a = self.encode_action(ai, aj)
        x = torch.cat([s, a, w.float()], dim=-1)
        return self.head(x)


class PolicyNet(nn.Module):
    """Preference-conditioned policy scoring network (not used by default CLI)."""

    def __init__(self, n_nodes: int, node_emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.emb = nn.Embedding(self.n_nodes, node_emb_dim)

        self.state_mlp = nn.Sequential(
            nn.Linear(self.n_nodes + node_emb_dim + 1 + 1 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.action_mlp = nn.Sequential(
            nn.Linear(2 * node_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.logit_head = nn.Linear(hidden_dim + hidden_dim, 1)

    def encode_state(self, mask: torch.Tensor, t: torch.Tensor, h0_rel: torch.Tensor, w: torch.Tensor, T: int) -> torch.Tensor:
        B, n = mask.shape
        idx = torch.arange(self.n_nodes, device=mask.device).unsqueeze(0).expand(B, -1)
        node_e = self.emb(idx)
        wmask = mask.unsqueeze(-1)
        agg = (node_e * wmask).sum(dim=1)
        denom = wmask.sum(dim=1).clamp_min(1.0)
        agg = agg / denom

        t_frac = (t.float() / float(max(1, T - 1))).unsqueeze(-1)
        h = ((h0_rel.float() - 1.0) / 0.2).clamp(-3.0, 3.0).unsqueeze(-1)
        x = torch.cat([mask, agg, t_frac, h, w.float()], dim=-1)
        return self.state_mlp(x)

    def encode_action(self, ai: torch.Tensor, aj: torch.Tensor) -> torch.Tensor:
        ei = self.emb(ai.long())
        ej = self.emb(aj.long())
        x = torch.cat([ei + ej, torch.abs(ei - ej)], dim=-1)
        return self.action_mlp(x)

    def logits_for_actions(
        self,
        mask: torch.Tensor,
        t: torch.Tensor,
        h0_rel: torch.Tensor,
        w: torch.Tensor,
        ai: torch.Tensor,
        aj: torch.Tensor,
        T: int,
    ) -> torch.Tensor:
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if h0_rel.dim() == 0:
            h0_rel = h0_rel.unsqueeze(0)
        if w.dim() == 1:
            w = w.unsqueeze(0)

        s = self.encode_state(mask, t, h0_rel, w, T)  # (1,h)
        s = s.expand(ai.shape[0], -1)  # (A,h)
        a = self.encode_action(ai, aj)  # (A,h)
        x = torch.cat([s, a], dim=-1)
        return self.logit_head(x).squeeze(-1)  # (A,)


class ValueNet(nn.Module):
    def __init__(self, n_nodes: int, node_emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.emb = nn.Embedding(self.n_nodes, node_emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.n_nodes + node_emb_dim + 1 + 1 + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, mask: torch.Tensor, t: torch.Tensor, h0_rel: torch.Tensor, w: torch.Tensor, T: int) -> torch.Tensor:
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        B, n = mask.shape
        idx = torch.arange(self.n_nodes, device=mask.device).unsqueeze(0).expand(B, -1)
        node_e = self.emb(idx)
        wmask = mask.unsqueeze(-1)
        agg = (node_e * wmask).sum(dim=1)
        denom = wmask.sum(dim=1).clamp_min(1.0)
        agg = agg / denom

        t_frac = (t.float() / float(max(1, T - 1))).unsqueeze(-1)
        h = ((h0_rel.float() - 1.0) / 0.2).clamp(-3.0, 3.0).unsqueeze(-1)
        x = torch.cat([mask, agg, t_frac, h, w.float()], dim=-1)
        return self.mlp(x).squeeze(-1)
# Preference sampling
# =========================


def normalize_weights(w_var: float, w_mean: float) -> np.ndarray:
    wv = float(w_var)
    wm = float(w_mean)
    s = wv + wm
    if s <= 0:
        raise ValueError("w_var + w_mean must be > 0")
    return np.asarray([wv / s, wm / s], dtype=np.float32)


def weight_grid(step: float = 0.1, include_ends: bool = False) -> List[np.ndarray]:
    """Build a simple 2D weight grid along w_var in (0,1)."""
    st = float(step)
    if st <= 0 or st >= 1:
        raise ValueError("grid step must be in (0,1)")
    vals = np.arange(0.0, 1.0 + 1e-9, st, dtype=np.float64)
    if not include_ends:
        vals = vals[(vals > 1e-9) & (vals < 1.0 - 1e-9)]
    out: List[np.ndarray] = []
    for v in vals.tolist():
        out.append(normalize_weights(v, 1.0 - v))
    return out


def sample_preference(
    alpha_var: float,
    alpha_mean: float,
    rng: np.random.Generator,
    mode: str = "mix",
    grid_step: float = 0.1,
    grid_prob: float = 0.5,
) -> np.ndarray:
    """Sample a preference vector w=[w_var,w_mean].

    mode:
      - "dirichlet": w ~ Dirichlet(alpha_var, alpha_mean)
      - "grid":      w sampled uniformly from {step,2*step,...,1-step}
      - "mix":       with prob=grid_prob sample from grid, else Dirichlet
    """
    m = str(mode).lower()
    if m not in ("dirichlet", "grid", "mix"):
        raise ValueError("pref sampling mode must be one of: dirichlet | grid | mix")

    if m == "dirichlet":
        w = rng.dirichlet(np.asarray([float(alpha_var), float(alpha_mean)], dtype=np.float64))
        return w.astype(np.float32)

    if m == "grid":
        grid = weight_grid(step=grid_step, include_ends=False)
        return grid[int(rng.integers(0, len(grid)))]

    # mix
    if float(rng.random()) < float(grid_prob):
        grid = weight_grid(step=grid_step, include_ends=False)
        return grid[int(rng.integers(0, len(grid)))]
    w = rng.dirichlet(np.asarray([float(alpha_var), float(alpha_mean)], dtype=np.float64))
    return w.astype(np.float32)


# =========================
# Action selection helpers
# =========================


def eps_by_step(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return eps_end
    frac = step / float(max(1, decay_steps))
    return eps_start + frac * (eps_end - eps_start)


@torch.no_grad()
def select_action_dmoqn(
    net: MOQNetwork,
    env: IrrigationSchedulingEnv,
    obs: Dict,
    w: np.ndarray,
    cfg: EnvConfig,
    dcfg: DMOQNConfig,
    global_step: int,
    device: torch.device,
) -> Tuple[int, Optional[Tuple[int, int]]]:
    feas = env.feasible_actions()
    if feas.size == 0:
        return -1, None

    eps = eps_by_step(global_step, dcfg.eps_start, dcfg.eps_end, dcfg.eps_decay_steps)
    if random.random() < eps:
        a = int(np.random.choice(feas))
        i = int(env.act_i[a])
        j = int(env.act_j[a])
        return a, (i, j)

    mask = torch.tensor(obs["mask"], dtype=torch.float32, device=device).unsqueeze(0)
    t = torch.tensor([obs["t"]], dtype=torch.int64, device=device)
    h0 = torch.tensor([obs["h0_rel"]], dtype=torch.float32, device=device)
    w_t = torch.tensor(w, dtype=torch.float32, device=device).unsqueeze(0)

    ai = torch.tensor(env.act_i[feas], dtype=torch.int64, device=device)
    aj = torch.tensor(env.act_j[feas], dtype=torch.int64, device=device)

    qvec = net(
        mask.expand(ai.shape[0], -1),
        t.expand(ai.shape[0]),
        h0.expand(ai.shape[0]),
        ai,
        aj,
        w_t.expand(ai.shape[0], -1),
        cfg.n_groups,
    )
    q = (qvec * w_t.expand(ai.shape[0], -1)).sum(dim=-1)
    best = int(torch.argmax(q).item())
    a = int(feas[best])
    i = int(env.act_i[a])
    j = int(env.act_j[a])
    return a, (i, j)


@torch.no_grad()
def greedy_action_dmoqn(
    net: MOQNetwork,
    env: IrrigationSchedulingEnv,
    obs: Dict,
    w: np.ndarray,
    cfg: EnvConfig,
    device: torch.device,
) -> Tuple[int, Optional[Tuple[int, int]]]:
    feas = env.feasible_actions()
    if feas.size == 0:
        return -1, None

    mask = torch.tensor(obs["mask"], dtype=torch.float32, device=device).unsqueeze(0)
    t = torch.tensor([obs["t"]], dtype=torch.int64, device=device)
    h0 = torch.tensor([obs["h0_rel"]], dtype=torch.float32, device=device)
    w_t = torch.tensor(w, dtype=torch.float32, device=device).unsqueeze(0)

    ai = torch.tensor(env.act_i[feas], dtype=torch.int64, device=device)
    aj = torch.tensor(env.act_j[feas], dtype=torch.int64, device=device)

    qvec = net(
        mask.expand(ai.shape[0], -1),
        t.expand(ai.shape[0]),
        h0.expand(ai.shape[0]),
        ai,
        aj,
        w_t.expand(ai.shape[0], -1),
        cfg.n_groups,
    )
    q = (qvec * w_t.expand(ai.shape[0], -1)).sum(dim=-1)
    best = int(torch.argmax(q).item())
    a = int(feas[best])
    i = int(env.act_i[a])
    j = int(env.act_j[a])
    return a, (i, j)


def dmoqn_update(
    net: MOQNetwork,
    target: MOQNetwork,
    buf: ReplayBuffer,
    env_for_masking: IrrigationSchedulingEnv,
    group_table: GroupTable,
    cfg: EnvConfig,
    dcfg: DMOQNConfig,
    optim: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    batch = buf.sample(dcfg.batch_size)

    mask = torch.tensor(batch["mask"], dtype=torch.float32, device=device)
    t = torch.tensor(batch["t"], dtype=torch.int64, device=device)
    h0 = torch.tensor(batch["h0_rel"], dtype=torch.float32, device=device)
    ai = torch.tensor(batch["ai"], dtype=torch.int64, device=device)
    aj = torch.tensor(batch["aj"], dtype=torch.int64, device=device)
    r = torch.tensor(batch["r"], dtype=torch.float32, device=device)
    nmask = torch.tensor(batch["nmask"], dtype=torch.float32, device=device)
    nt = torch.tensor(batch["nt"], dtype=torch.int64, device=device)
    nh0 = torch.tensor(batch["nh0_rel"], dtype=torch.float32, device=device)
    done = torch.tensor(batch["done"], dtype=torch.float32, device=device)
    w = torch.tensor(batch["w"], dtype=torch.float32, device=device)

    # current Q vector
    qvec = net(mask, t, h0, ai, aj, w, cfg.n_groups)  # (B,2)

    with torch.no_grad():
        q_next_vec = torch.zeros_like(qvec)

        for b in range(qvec.shape[0]):
            if done[b].item() >= 0.5:
                q_next_vec[b] = 0.0
                continue

            rem = nmask[b].cpu().numpy().astype(bool)
            rel_b = float(nh0[b].item())

            rem_cnt = int(np.sum(rem))
            if rem_cnt <= 0:
                q_next_vec[b] = 0.0
                continue

            feas_h = group_table.feasible_mask(rel_b)

            # candidate actions for next state under the *same* constraints as env.feasible_actions()
            if rem_cnt == 1:
                if not cfg.allow_last_single:
                    q_next_vec[b] = 0.0
                    continue
                u = int(np.nonzero(rem)[0][0])
                idx = np.asarray([env_for_masking.solo_offset + u], dtype=np.int64)
                if idx[0] < 0 or idx[0] >= env_for_masking.n_actions or (not feas_h[idx[0]]):
                    q_next_vec[b] = 0.0
                    continue
            else:
                if cfg.use_anchor_pairing:
                    anchor = int(np.nonzero(rem)[0][0])
                    cand = env_for_masking.anchor_pair_actions[anchor]
                    if cand.size == 0:
                        q_next_vec[b] = 0.0
                        continue
                    ii = env_for_masking.act_i[cand]
                    jj = env_for_masking.act_j[cand]
                    m = feas_h[cand] & rem[ii] & rem[jj]
                    idx = cand[np.nonzero(m)[0]]
                else:
                    cand = np.arange(env_for_masking.n_pairs, dtype=np.int64)
                    ii = env_for_masking.act_i[cand]
                    jj = env_for_masking.act_j[cand]
                    m = feas_h[cand] & rem[ii] & rem[jj]
                    idx = cand[np.nonzero(m)[0]]

                if idx.size == 0:
                    q_next_vec[b] = 0.0
                    continue

            ai_c = torch.tensor(env_for_masking.act_i[idx], dtype=torch.int64, device=device)
            aj_c = torch.tensor(env_for_masking.act_j[idx], dtype=torch.int64, device=device)

            mask_b = nmask[b].unsqueeze(0).expand(ai_c.shape[0], -1)
            t_b = nt[b].expand(ai_c.shape[0])
            h0_b = nh0[b].expand(ai_c.shape[0])
            w_b = w[b].unsqueeze(0).expand(ai_c.shape[0], -1)

            qv_online = net(mask_b, t_b, h0_b, ai_c, aj_c, w_b, cfg.n_groups)
            q_online = (qv_online * w_b).sum(dim=-1)
            best_idx = int(torch.argmax(q_online).item())

            qv_t = target(
                mask_b[best_idx : best_idx + 1],
                t_b[best_idx : best_idx + 1],
                h0_b[best_idx : best_idx + 1],
                ai_c[best_idx : best_idx + 1],
                aj_c[best_idx : best_idx + 1],
                w_b[best_idx : best_idx + 1],
                cfg.n_groups,
            )
            q_next_vec[b] = qv_t.squeeze(0)

        target_vec = r + (1.0 - done).unsqueeze(-1) * dcfg.gamma * q_next_vec

    loss = F.smooth_l1_loss(qvec, target_vec)

    optim.zero_grad(set_to_none=True)
    loss.backward()
    if dcfg.grad_clip is not None and dcfg.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), dcfg.grad_clip)
    optim.step()

    return float(loss.item())


@torch.no_grad()
def evaluate_policy_dmoqn(
    net: MOQNetwork,
    env: IrrigationSchedulingEnv,
    cfg: EnvConfig,
    dcfg: DMOQNConfig,
    device: torch.device,
    n_episodes: int,
    w_eval: np.ndarray,
) -> Dict[str, float]:
    vars_: List[float] = []
    means_: List[float] = []
    fail = 0

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        while not done:
            a, nodes = greedy_action_dmoqn(net, env, obs, w_eval, cfg, device)
            if a < 0:
                fail += 1
                break
            obs, r, done, info = env.step(a)
            if done:
                vars_.append(float(info.get("var", 0.0)))
                means_.append(float(info.get("mean", 0.0)))

    out = {
        "episodes": float(n_episodes),
        "fail": float(fail),
        "fail_rate": float(fail) / float(max(1, n_episodes)),
        "var_mean": float(np.mean(vars_)) if vars_ else float("nan"),
        "var_median": float(np.median(vars_)) if vars_ else float("nan"),
        "mean_mean": float(np.mean(means_)) if means_ else float("nan"),
        "mean_median": float(np.median(means_)) if means_ else float("nan"),
    }
    return out


def train_dmoqn(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    outdir = ensure_dir(args.out)

    # Load network and evaluator
    nodes = load_nodes_xlsx(args.nodes)
    edges = load_pipes_xlsx(args.pipes)
    evaluator = TreeHydraulicEvaluator(nodes=nodes, edges=edges, root=args.root, H0=args.H0, Hmin=args.Hmin)

    base_nodes, pairs_i, pairs_j = build_base_nodes_and_pairs(nodes)
    _, lateral_to_node = build_lateral_ids_for_field_nodes(base_nodes)
    act_i, act_j, n_pairs = build_actions_with_solo(base_nodes, pairs_i, pairs_j)

    # Descendants mask for fault-induced isolation (restricted to field nodes).
    # If construction fails (e.g., non-tree or unknown edge format), we fall back to identity isolation
    # (fault isolates only itself).
    try:
        descendants_mask = compute_field_descendants_mask(nodes, edges, root=args.root, base_nodes=base_nodes)
    except Exception as e:
        print(f"[Warn] descendants mask build failed: {e}. Using identity isolation.")
        n = len(base_nodes)
        descendants_mask = np.zeros((n, n), dtype=np.bool_)
        np.fill_diagonal(descendants_mask, True)

    # Build H0 grid for precompute (used for interpolation even in continuous mode)
    if str(getattr(args, "h0_mode", "discrete")).lower() == "continuous":
        scenario_rel = np.linspace(float(args.h0_rel_min), float(args.h0_rel_max), int(args.scenario_k)).tolist()
    else:
        scenario_rel = list(args.scenario_rel[: int(args.scenario_k)])

    scenario_rel = sorted([float(x) for x in scenario_rel])
    if len(scenario_rel) != int(args.scenario_k):
        raise ValueError("scenario_k and scenario_rel length mismatch")
    if len(set(scenario_rel)) != len(scenario_rel):
        raise ValueError("scenario_rel contains duplicates; must be strictly increasing")

    env_cfg = EnvConfig(
        q_lateral=args.q_lateral,
        scenario_k=int(args.scenario_k),
        scenario_rel=tuple(scenario_rel),
        h0_mode=str(getattr(args, "h0_mode", "discrete")).lower(),
        h0_rel_min=float(getattr(args, "h0_rel_min", 0.8)),
        h0_rel_max=float(getattr(args, "h0_rel_max", 1.2)),
        fault_enable=bool(getattr(args, 'fault_enable', 0)),
        allow_last_single=bool(getattr(args, 'allow_last_single', 1)),
        use_anchor_pairing=bool(getattr(args, 'use_anchor_pairing', 1)),
        infeasible_penalty=args.infeasible_penalty,
    )

    dcfg = DMOQNConfig(
        total_env_steps=args.total_steps,
        eval_every_steps=args.eval_every,
        eval_episodes=args.eval_episodes,
        eps_decay_steps=args.eps_decay,
        pref_alpha_var=args.pref_alpha_var,
        pref_alpha_mean=args.pref_alpha_mean,
        reward_norm=bool(args.reward_norm),
    )

    group_table = GroupTable(
        evaluator=evaluator,
        base_nodes=base_nodes,
        lateral_to_node=lateral_to_node,
        act_i=act_i,
        act_j=act_j,
        n_pairs=n_pairs,
        H0_base=args.H0,
        Hmin=args.Hmin,
        q_lateral=args.q_lateral,
        scenario_rel=scenario_rel,
    )

    if int(args.precompute) != 1:
        raise ValueError("This training script requires --precompute 1 (to enable masking and interpolation).")

    group_table.precompute(verbose=True)

    # RNG
    rng = np.random.default_rng(args.seed)
    env = IrrigationSchedulingEnv(base_nodes, act_i, act_j, n_pairs, group_table, descendants_mask, env_cfg, rng)

    device = torch.device("cuda" if (args.cuda and torch.cuda.is_available()) else "cpu")
    net = MOQNetwork(n_nodes=len(base_nodes), node_emb_dim=dcfg.node_emb_dim, hidden_dim=dcfg.hidden_dim).to(device)
    target = MOQNetwork(n_nodes=len(base_nodes), node_emb_dim=dcfg.node_emb_dim, hidden_dim=dcfg.hidden_dim).to(device)
    target.load_state_dict(net.state_dict())
    target.eval()

    optim = torch.optim.Adam(net.parameters(), lr=dcfg.learning_rate)
    buf = ReplayBuffer(dcfg.buffer_size, n_nodes=len(base_nodes))

    # reward normalization
    rnorm = RunningNorm2(eps=dcfg.reward_norm_eps)

    # logging
    log_path = outdir / "train_log.csv"
    with log_path.open("w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(
            [
                "global_step",
                "episode",
                "ep_len",
                "w_var",
                "w_mean",
                "final_var",
                "final_mean",
                "fail",
                "buffer_size",
                "loss_last",
                "eps",
                "h0_mode",
            ]
        )

    global_step = 0
    episode = 0
    loss_last = float("nan")

    t0 = time.perf_counter()

    # periodic evaluation preference grid (small simplex line grid)
    eval_ws = make_weight_grid_line(args.eval_grid)

    # Keep a monotone (non-decreasing) reference point for comparable HV across evaluations
    hv_ref: tuple[float, float] | None = None

    # Use a separate RNG/env for evaluation to avoid perturbing training randomness
    rng_eval = np.random.default_rng(int(args.seed) + 999)
    eval_env = IrrigationSchedulingEnv(base_nodes, act_i, act_j, n_pairs, group_table, descendants_mask, env_cfg, rng_eval)

    best_hv = -float("inf")
    best_score = float("inf")  # multi-weight average score (lower is better)
    best_path = outdir / "best_model.pt"

    # evaluation logs
    eval_sweep_path = outdir / "eval_sweep.csv"
    eval_summary_path = outdir / "eval_summary.csv"
    if not eval_sweep_path.exists():
        with eval_sweep_path.open("w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["global_step", "w_var", "w_mean", "episodes", "fail_rate", "var_mean", "mean_mean", "score"])
    if not eval_summary_path.exists():
        with eval_summary_path.open("w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["global_step", "hv", "avg_score", "feasible_w", "total_w", "mean_fail_rate", "ref_var", "ref_mean", "saved_best"])

    while global_step < dcfg.total_env_steps:
        episode += 1
        obs = env.reset()
        done = False
        ep_len = 0

        w_pref = sample_preference(dcfg.pref_alpha_var, dcfg.pref_alpha_mean, rng, mode=str(getattr(args, "pref_mode", "mix")).lower(), grid_step=float(getattr(args, "pref_grid_step", 0.1)), grid_prob=float(getattr(args, "pref_grid_prob", 0.7)))
        final_var = float("nan")
        final_mean = float("nan")
        fail = 0

        while not done:
            a, nodes_ij = select_action_dmoqn(net, env, obs, w_pref, env_cfg, dcfg, global_step, device)

            if a < 0 or nodes_ij is None:
                r_vec = np.asarray([-env_cfg.infeasible_penalty, -env_cfg.infeasible_penalty], dtype=np.float32)
                if dcfg.reward_norm:
                    rnorm.update(r_vec)
                    r_vec_n = rnorm.normalize(r_vec).astype(np.float32)
                else:
                    r_vec_n = r_vec

                # terminal transition (self-loop)
                buf.add(
                    mask=np.asarray(obs["mask"], dtype=np.float32),
                    t=int(obs["t"]),
                    h0_rel=float(obs["h0_rel"]),
                    action_nodes=(0, 0),
                    r_vec=r_vec_n,
                    nmask=np.asarray(obs["mask"], dtype=np.float32),
                    nt=int(obs["t"]),
                    nh0_rel=float(obs["h0_rel"]),
                    done=True,
                    w=w_pref,
                )
                fail = 1
                break

            nobs, r_vec, done, info = env.step(a)

            final_var = float(info.get("var", 0.0))
            final_mean = float(info.get("mean", 0.0))

            if dcfg.reward_norm:
                rnorm.update(r_vec)
                r_vec_n = rnorm.normalize(r_vec).astype(np.float32)
            else:
                r_vec_n = r_vec

            buf.add(
                mask=np.asarray(obs["mask"], dtype=np.float32),
                t=int(obs["t"]),
                h0_rel=float(obs["h0_rel"]),
                action_nodes=nodes_ij,
                r_vec=r_vec_n,
                nmask=np.asarray(nobs["mask"], dtype=np.float32),
                nt=int(nobs["t"]),
                nh0_rel=float(nobs["h0_rel"]),
                done=bool(done),
                w=w_pref,
            )

            obs = nobs
            ep_len += 1
            global_step += 1

            # update
            if buf.size >= dcfg.train_after_steps and (global_step % dcfg.train_every == 0):
                net.train()
                loss_last = dmoqn_update(
                    net=net,
                    target=target,
                    buf=buf,
                    env_for_masking=env,
                    group_table=group_table,
                    cfg=env_cfg,
                    dcfg=dcfg,
                    optim=optim,
                    device=device,
                )
                net.eval()

            # target update
            if global_step > 0 and (global_step % dcfg.target_update_interval == 0):
                target.load_state_dict(net.state_dict())

            if global_step >= dcfg.total_env_steps:
                break

        eps_now = eps_by_step(global_step, dcfg.eps_start, dcfg.eps_end, dcfg.eps_decay_steps)

        # log episode
        with log_path.open("a", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(
                [
                    global_step,
                    episode,
                    ep_len,
                    float(w_pref[0]),
                    float(w_pref[1]),
                    final_var,
                    final_mean,
                    fail,
                    buf.size,
                    loss_last,
                    eps_now,
                    env_cfg.h0_mode,
                ]
            )

        # periodic evaluation ===
        if global_step > 0 and (global_step % dcfg.eval_every_steps == 0):
            net.eval()

            rows = []
            pts = []
            scores = []
            fail_rates = []
            var_list = []
            mean_list = []

            for w in eval_ws:
                w_eval = np.asarray(w, dtype=np.float32)
                stats = evaluate_policy_dmoqn(net, eval_env, env_cfg, dcfg, device, dcfg.eval_episodes, w_eval)

                var_m = float(stats["var_mean"])
                mean_m = float(stats["mean_mean"])
                fail_rate = float(stats["fail_rate"])

                score = w_eval[0] * var_m + w_eval[1] * mean_m

                rows.append(
                    [
                        global_step,
                        float(w_eval[0]),
                        float(w_eval[1]),
                        int(dcfg.eval_episodes),
                        fail_rate,
                        var_m,
                        mean_m,
                        score,
                    ]
                )

                fail_rates.append(fail_rate)
                if math.isfinite(var_m) and math.isfinite(mean_m) and fail_rate < 0.5:
                    pts.append((var_m, mean_m))
                    scores.append(score)
                    var_list.append(var_m)
                    mean_list.append(mean_m)

            # Append sweep CSV
            with eval_sweep_path.open("a", newline="") as f:
                wcsv = csv.writer(f)
                wcsv.writerows(rows)

            avg_score = float(np.mean(scores)) if scores else float("inf")
            mean_fail = float(np.mean(fail_rates)) if fail_rates else 1.0

            # Update monotone HV reference point (use worst observed among the grid + margin)
            saved_best = 0
            hv = 0.0
            if var_list and mean_list:
                v_worst = float(np.max(var_list))
                m_worst = float(np.max(mean_list))
                cand_ref = (
                    v_worst * (1.0 + float(args.hv_ref_margin)) + 1e-6,
                    m_worst * (1.0 + float(args.hv_ref_margin)) + 1e-6,
                )
                if hv_ref is None:
                    hv_ref = cand_ref
                else:
                    hv_ref = (max(hv_ref[0], cand_ref[0]), max(hv_ref[1], cand_ref[1]))

                if pts:
                    hv = hypervolume_2d_min(np.asarray(pts, dtype=np.float64), hv_ref)

            feasible_w = int(len(pts))
            total_w = int(len(eval_ws))

            print(
                f"[EvalSweep] step={global_step} grid={total_w} feasible={feasible_w} "
                f"mean_fail_rate={mean_fail:.3f} hv={hv:.6g} avg_score={avg_score:.6g} "
                f"ref=({0.0 if hv_ref is None else hv_ref[0]:.6g},{0.0 if hv_ref is None else hv_ref[1]:.6g})"
            )

            # Best checkpoint selection
            improved = False
            if args.ckpt_metric == "hv":
                improved = hv > best_hv + 1e-12
            elif args.ckpt_metric == "score":
                improved = avg_score < best_score - 1e-12
            else:
                # hybrid: maximize HV; tie-break by avg_score
                if hv > best_hv + 1e-12:
                    improved = True
                elif abs(hv - best_hv) <= 1e-12 and avg_score < best_score - 1e-12:
                    improved = True

            if improved:
                best_hv = hv
                best_score = avg_score
                torch.save(
                    {
                        "algo": "dmoqn",
                        "h0_input": "rel_scalar",
                        "model": net.state_dict(),
                        "n_nodes": len(base_nodes),
                        "node_emb_dim": dcfg.node_emb_dim,
                        "hidden_dim": dcfg.hidden_dim,
                        "env_cfg": env_cfg.__dict__,
                        "dmoqn_cfg": dcfg.__dict__,
                        "scenario_rel_grid": scenario_rel,
                        "seed": args.seed,
                        "root": args.root,
                        "H0": float(args.H0),
                        "Hmin": float(args.Hmin),
                        "q_lateral": float(args.q_lateral),
                        "eval_grid": int(args.eval_grid),
                        "ckpt_metric": str(args.ckpt_metric),
                        "hv_ref": None if hv_ref is None else (float(hv_ref[0]), float(hv_ref[1])),
                        "eval_hv": float(hv),
                        "eval_avg_score": float(avg_score),
                        "eval_feasible_w": feasible_w,
                        "eval_total_w": total_w,
                    },
                    best_path,
                )
                saved_best = 1
                print(
                    f"[Checkpoint] saved best_model.pt (best_hv={best_hv:.6g}, "
                    f"best_avg_score={best_score:.6g}, metric={args.ckpt_metric})"
                )

            # Append summary CSV
            with eval_summary_path.open("a", newline="") as f:
                wcsv = csv.writer(f)
                wcsv.writerow(
                    [
                        global_step,
                        hv,
                        avg_score,
                        feasible_w,
                        total_w,
                        mean_fail,
                        0.0 if hv_ref is None else hv_ref[0],
                        0.0 if hv_ref is None else hv_ref[1],
                        saved_best,
                    ]
                )

    elapsed = time.perf_counter() - t0
    print(f"[Done] training finished. steps={global_step} episodes={episode} elapsed={elapsed:.2f}s")
    print(f"Outputs in: {outdir}")


# Evaluation + Pareto sweep helpers
# =========================


def decode_schedule(
    base_nodes: List[str],
    schedule_ij: List[Tuple[int, int]],
) -> List[Dict[str, object]]:
    """Convert (i,j) index schedule to human-readable fields.

    If i==j, this is a solo group and only 2 laterals are opened.
    """
    out: List[Dict[str, object]] = []
    for step, (i, j) in enumerate(schedule_ij, start=1):
        ni = base_nodes[int(i)]
        nj = base_nodes[int(j)]
        if int(i) == int(j):
            lats = [f"{ni}_L", f"{ni}_R"]
        else:
            lats = [f"{ni}_L", f"{ni}_R", f"{nj}_L", f"{nj}_R"]
        out.append({"step": step, "node_i": ni, "node_j": nj, "laterals": lats})
    return out


def save_schedule_csv(path: Path, decoded: List[Dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "node_i", "node_j", "lateral_1", "lateral_2", "lateral_3", "lateral_4"])
        for row in decoded:
            lats = list(row["laterals"])  # type: ignore[index]
            while len(lats) < 4:
                lats.append("")
            w.writerow([row["step"], row["node_i"], row["node_j"], lats[0], lats[1], lats[2], lats[3]])


def load_dmoqn_checkpoint(ckpt_path: str | Path, device: torch.device) -> Tuple[MOQNetwork, Dict]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if ckpt.get("algo") not in (None, "dmoqn"):
        raise ValueError(f"Checkpoint algo mismatch: {ckpt.get('algo')}")

    # New checkpoints after continuous-H0 update include: h0_input="rel_scalar"
    if ckpt.get("h0_input", None) != "rel_scalar":
        raise ValueError(
            "Checkpoint is not compatible with the continuous-H0 model definition. "
            "Please retrain using the updated script (h0_input='rel_scalar')."
        )

    n_nodes = int(ckpt["n_nodes"])
    node_emb_dim = int(ckpt["node_emb_dim"])
    hidden_dim = int(ckpt["hidden_dim"])

    net = MOQNetwork(n_nodes=n_nodes, node_emb_dim=node_emb_dim, hidden_dim=hidden_dim).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt
@torch.no_grad()
def run_greedy_episode_dmoqn(
    net: MOQNetwork,
    env: IrrigationSchedulingEnv,
    cfg: EnvConfig,
    device: torch.device,
    w_eval: np.ndarray,
) -> Dict:
    obs = env.reset()
    schedule: List[Tuple[int, int]] = []
    h0_hist: List[float] = [float(obs["h0_rel"])]

    done = False
    fail = 0
    final_var = float("nan")
    final_mean = float("nan")

    while not done:
        a, ij = greedy_action_dmoqn(net, env, obs, w_eval, cfg, device)
        if a < 0 or ij is None:
            fail = 1
            break
        schedule.append(ij)

        obs, r, done, info = env.step(a)
        h0_hist.append(float(obs["h0_rel"]))

        if done:
            final_var = float(info.get("var", 0.0))
            final_mean = float(info.get("mean", 0.0))

    return {
        "schedule": schedule,
        "h0_rel": h0_hist,
        "final_var": final_var,
        "final_mean": final_mean,
        "fail": fail,
    }
def evaluate_cmd(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    outdir = ensure_dir(args.out)

    # Build evaluator + environment
    nodes = load_nodes_xlsx(args.nodes)
    edges = load_pipes_xlsx(args.pipes)
    evaluator = TreeHydraulicEvaluator(nodes=nodes, edges=edges, root=args.root, H0=args.H0, Hmin=args.Hmin)

    base_nodes, pairs_i, pairs_j = build_base_nodes_and_pairs(nodes)
    _, lateral_to_node = build_lateral_ids_for_field_nodes(base_nodes)
    act_i, act_j, n_pairs = build_actions_with_solo(base_nodes, pairs_i, pairs_j)

    try:
        descendants_mask = compute_field_descendants_mask(nodes, edges, root=args.root, base_nodes=base_nodes)
    except Exception as e:
        print(f"[Warn] descendants mask build failed: {e}. Using identity isolation.")
        n = len(base_nodes)
        descendants_mask = np.zeros((n, n), dtype=np.bool_)
        np.fill_diagonal(descendants_mask, True)


    # Precompute grid (for interpolation)
    if str(getattr(args, "h0_mode", "discrete")).lower() == "continuous":
        scenario_rel = np.linspace(float(args.h0_rel_min), float(args.h0_rel_max), int(args.scenario_k)).tolist()
    else:
        scenario_rel = list(args.scenario_rel[: int(args.scenario_k)])
    scenario_rel = sorted([float(x) for x in scenario_rel])
    if len(set(scenario_rel)) != len(scenario_rel):
        raise ValueError("scenario_rel contains duplicates; must be strictly increasing")

    group_table = GroupTable(
        evaluator=evaluator,
        base_nodes=base_nodes,
        lateral_to_node=lateral_to_node,
        act_i=act_i,
        act_j=act_j,
        n_pairs=n_pairs,
        H0_base=args.H0,
        Hmin=args.Hmin,
        q_lateral=args.q_lateral,
        scenario_rel=scenario_rel,
    )

    if int(args.precompute) != 1:
        raise ValueError("This evaluation requires --precompute 1 (to enable masking and interpolation).")
    group_table.precompute(verbose=True)

    env_cfg = EnvConfig(
        q_lateral=args.q_lateral,
        scenario_k=int(args.scenario_k),
        scenario_rel=tuple(scenario_rel),
        h0_mode=str(getattr(args, "h0_mode", "discrete")).lower(),
        h0_rel_min=float(getattr(args, "h0_rel_min", 0.8)),
        h0_rel_max=float(getattr(args, "h0_rel_max", 1.2)),
        fault_enable=bool(getattr(args, 'fault_enable', 0)),
        allow_last_single=bool(getattr(args, 'allow_last_single', 1)),
        use_anchor_pairing=bool(getattr(args, 'use_anchor_pairing', 1)),
        infeasible_penalty=args.infeasible_penalty,
    )

    rng = np.random.default_rng(args.seed)
    env = IrrigationSchedulingEnv(base_nodes, act_i, act_j, n_pairs, group_table, descendants_mask, env_cfg, rng)

    device = torch.device("cuda" if (args.cuda and torch.cuda.is_available()) else "cpu")

    w_eval = np.asarray([args.w_var, args.w_mean], dtype=np.float32)
    w_eval = w_eval / float(max(1e-12, float(np.sum(w_eval))))

    if args.algo.lower() == "dmoqn":
        net, ckpt = load_dmoqn_checkpoint(args.model, device)
        stats = evaluate_policy_dmoqn(net, env, env_cfg, DMOQNConfig(), device, args.episodes, w_eval)

        # also save one representative greedy schedule
        rep = run_greedy_episode_dmoqn(net, env, env_cfg, device, w_eval)
        decoded = decode_schedule(base_nodes, rep["schedule"])
        save_schedule_csv(outdir / "schedule.csv", decoded)

        # save h0 history for that representative episode
        with (outdir / "h0_rel_episode.json").open("w", encoding="utf-8") as f:
            json.dump({"h0_rel": rep["h0_rel"]}, f, indent=2, ensure_ascii=False)

    else:
        raise ValueError("Only dmoqn evaluation is included in this script.")

    # dump stats
    with (outdir / "eval_stats.json").open("w", encoding="utf-8") as f:
        json.dump({"w": w_eval.tolist(), "stats": stats, "h0_mode": env_cfg.h0_mode}, f, indent=2, ensure_ascii=False)

    print(f"[Eval] saved stats to {outdir / 'eval_stats.json'}")
    print(f"[Eval] saved schedule to {outdir / 'schedule.csv'}")
def pareto_sweep_cmd(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    outdir = ensure_dir(args.out)

    # Build evaluator + environment
    nodes = load_nodes_xlsx(args.nodes)
    edges = load_pipes_xlsx(args.pipes)
    evaluator = TreeHydraulicEvaluator(nodes=nodes, edges=edges, root=args.root, H0=args.H0, Hmin=args.Hmin)

    base_nodes, pairs_i, pairs_j = build_base_nodes_and_pairs(nodes)
    _, lateral_to_node = build_lateral_ids_for_field_nodes(base_nodes)
    act_i, act_j, n_pairs = build_actions_with_solo(base_nodes, pairs_i, pairs_j)

    try:
        descendants_mask = compute_field_descendants_mask(nodes, edges, root=args.root, base_nodes=base_nodes)
    except Exception as e:
        print(f"[Warn] descendants mask build failed: {e}. Using identity isolation.")
        n = len(base_nodes)
        descendants_mask = np.zeros((n, n), dtype=np.bool_)
        np.fill_diagonal(descendants_mask, True)


    # Precompute grid (for interpolation)
    if str(getattr(args, "h0_mode", "discrete")).lower() == "continuous":
        scenario_rel = np.linspace(float(args.h0_rel_min), float(args.h0_rel_max), int(args.scenario_k)).tolist()
    else:
        scenario_rel = list(args.scenario_rel[: int(args.scenario_k)])
    scenario_rel = sorted([float(x) for x in scenario_rel])
    if len(set(scenario_rel)) != len(scenario_rel):
        raise ValueError("scenario_rel contains duplicates; must be strictly increasing")

    group_table = GroupTable(
        evaluator=evaluator,
        base_nodes=base_nodes,
        lateral_to_node=lateral_to_node,
        act_i=act_i,
        act_j=act_j,
        n_pairs=n_pairs,
        H0_base=args.H0,
        Hmin=args.Hmin,
        q_lateral=args.q_lateral,
        scenario_rel=scenario_rel,
    )
    if int(args.precompute) != 1:
        raise ValueError("This sweep requires --precompute 1 (to enable masking and interpolation).")
    group_table.precompute(verbose=True)

    env_cfg = EnvConfig(
        q_lateral=args.q_lateral,
        scenario_k=int(args.scenario_k),
        scenario_rel=tuple(scenario_rel),
        h0_mode=str(getattr(args, "h0_mode", "discrete")).lower(),
        h0_rel_min=float(getattr(args, "h0_rel_min", 0.8)),
        h0_rel_max=float(getattr(args, "h0_rel_max", 1.2)),
        fault_enable=bool(getattr(args, 'fault_enable', 0)),
        allow_last_single=bool(getattr(args, 'allow_last_single', 1)),
        use_anchor_pairing=bool(getattr(args, 'use_anchor_pairing', 1)),
        infeasible_penalty=args.infeasible_penalty,
    )

    rng = np.random.default_rng(args.seed)
    env = IrrigationSchedulingEnv(base_nodes, act_i, act_j, n_pairs, group_table, descendants_mask, env_cfg, rng)

    device = torch.device("cuda" if (args.cuda and torch.cuda.is_available()) else "cpu")
    net, ckpt = load_dmoqn_checkpoint(args.model, device)

    grid = int(args.grid)
    if grid < 2:
        raise ValueError("grid must be >=2")

    rows: List[Dict[str, float]] = []
    for k in range(grid):
        w_var = k / float(grid - 1)
        w_mean = 1.0 - w_var
        w = np.asarray([w_var, w_mean], dtype=np.float32)
        stats = evaluate_policy_dmoqn(net, env, env_cfg, DMOQNConfig(), device, args.episodes, w)
        rows.append(
            {
                "w_var": float(w_var),
                "w_mean": float(w_mean),
                "fail_rate": float(stats["fail_rate"]),
                "var_mean": float(stats["var_mean"]),
                "mean_mean": float(stats["mean_mean"]),
            }
        )
        print(
            f"[Sweep] w_var={w_var:.2f} w_mean={w_mean:.2f} "
            f"fail_rate={stats['fail_rate']:.3f} var={stats['var_mean']:.6g} mean={stats['mean_mean']:.6g}"
        )

    csv_path = outdir / "pareto_sweep.csv"
    with csv_path.open("w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["w_var", "w_mean", "fail_rate", "var_mean", "mean_mean"])
        for r in rows:
            wcsv.writerow([r["w_var"], r["w_mean"], r["fail_rate"], r["var_mean"], r["mean_mean"]])

    print(f"[Sweep] saved: {csv_path}")
# CLI
# =========================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # Shared
    def add_shared(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--nodes", type=str, required=True)
        sp.add_argument("--pipes", type=str, required=True)
        sp.add_argument("--root", type=str, required=True)
        sp.add_argument("--H0", type=float, required=True)
        sp.add_argument("--Hmin", type=float, required=True)
        sp.add_argument("--q_lateral", type=float, default=0.012)
        sp.add_argument("--scenario_k", type=int, default=3)
        sp.add_argument("--scenario_rel", type=float, nargs="+", default=[0.9, 1.0, 1.1])
        sp.add_argument("--h0_mode", type=str, default="continuous", choices=["discrete", "continuous"])
        sp.add_argument("--h0_rel_min", type=float, default=0.9)
        sp.add_argument("--h0_rel_max", type=float, default=1.1)
        sp.add_argument("--precompute", type=int, default=1)
        sp.add_argument("--infeasible_penalty", type=float, default=50.0)
        sp.add_argument("--fault_enable", type=int, default=0)
        sp.add_argument("--allow_last_single", type=int, default=1)
        sp.add_argument("--use_anchor_pairing", type=int, default=1)
        sp.add_argument("--cuda", type=int, default=1)
        sp.add_argument("--seed", type=int, default=123)

    # train_dmoqn
    sp = sub.add_parser("train_dmoqn")
    add_shared(sp)
    sp.add_argument("--out", type=str, required=True)
    sp.add_argument("--total_steps", type=int, default=400_000)
    sp.add_argument("--eval_every", type=int, default=20_000)
    sp.add_argument("--eval_episodes", type=int, default=200)
    sp.add_argument("--eval_grid", type=int, default=7, help="Small weight grid size for periodic multi-weight evaluation")
    sp.add_argument(
    "--ckpt_metric",
    type=str,
    default="hybrid",
    choices=["hybrid", "hv", "score"],
    help="Best-checkpoint selection: hv=maximize hypervolume; score=minimize multi-weight average score; hybrid=hv then score",
    )
    sp.add_argument("--hv_ref_margin", type=float, default=0.10, help="Relative margin for HV reference point (monotone non-decreasing)")
    sp.add_argument("--eps_decay", type=int, default=150_000)
    sp.add_argument("--pref_alpha_var", type=float, default=3.0)
    sp.add_argument("--pref_alpha_mean", type=float, default=2.0)
    sp.add_argument(
        "--pref_mode",
        type=str,
        default="mix",
        choices=["dirichlet", "grid", "mix"],
        help="Preference sampling mode for w=[w_var,w_mean].",
    )
    sp.add_argument(
        "--pref_grid_step",
        type=float,
        default=0.1,
        help="Grid step for pref_mode=grid or mix (e.g., 0.1 gives 0.1..0.9).",
    )
    sp.add_argument(
        "--pref_grid_prob",
        type=float,
        default=0.7,
        help="When pref_mode=mix: probability of sampling from the grid instead of Dirichlet.",
    )
    sp.add_argument("--reward_norm", type=int, default=1)

    # evaluate
    sp = sub.add_parser("evaluate")
    add_shared(sp)
    sp.add_argument("--model", type=str, required=True)
    sp.add_argument("--algo", type=str, default="dmoqn")
    sp.add_argument("--w_var", type=float, default=0.6)
    sp.add_argument("--w_mean", type=float, default=0.4)
    sp.add_argument("--episodes", type=int, default=200)
    sp.add_argument("--out", type=str, required=True)

    # pareto_sweep
    sp = sub.add_parser("pareto_sweep")
    add_shared(sp)
    sp.add_argument("--model", type=str, required=True)
    sp.add_argument("--algo", type=str, default="dmoqn")
    sp.add_argument("--grid", type=int, default=11)
    sp.add_argument("--episodes", type=int, default=200)
    sp.add_argument("--out", type=str, required=True)

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.cmd == "train_dmoqn":
        train_dmoqn(args)
    elif args.cmd == "evaluate":
        evaluate_cmd(args)
    elif args.cmd == "pareto_sweep":
        pareto_sweep_cmd(args)
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
