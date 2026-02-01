
"""
Fault contrast experiment:

  (A) train without fault -> test with fault
  (B) train with fault    -> test with fault

This script does NOT retrain by default. It assumes you already have:
  <no_fault_dir>/best_model.pt
  <with_fault_dir>/best_model.pt

Example:
  python run_eval_fault_contrast.py --nodes Nodes.xlsx --pipes Pipes.xlsx --root J0 --H0 25 --Hmin 0 \
      --no_fault_dir runs/no_fault --with_fault_dir runs/with_fault --out runs/fault_contrast_eval

Outputs:
  - out/fault_test_no_fault_train.csv
  - out/fault_test_fault_train.csv
  - out/fault_contrast_summary.csv
"""
import argparse
from pathlib import Path
import csv
import numpy as np
import torch

from morl_irrigation_dmoqn_fault_reopt import (
    EnvConfig,
    DMOQNConfig,
    MOQNetwork,
    GroupTable,
    IrrigationSchedulingEnv,
    build_base_nodes_and_pairs,
    build_actions_with_solo,
    build_lateral_ids_for_field_nodes,
    compute_field_descendants_mask,
    load_nodes_xlsx,
    load_pipes_xlsx,
    TreeHydraulicEvaluator,
    greedy_action_dmoqn,
    normalize_weights,
)


def load_net(ckpt_path: Path, n_nodes: int, device: torch.device) -> MOQNetwork:
    dcfg = DMOQNConfig()
    net = MOQNetwork(n_nodes=n_nodes, node_emb_dim=dcfg.node_emb_dim, hidden_dim=dcfg.hidden_dim).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    # Accept both raw state_dict and dict with "model"
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def eval_model(
    net: MOQNetwork,
    group_table: GroupTable,
    base_nodes: list[str],
    act_i: np.ndarray,
    act_j: np.ndarray,
    n_pairs: int,
    descendants_mask: np.ndarray,
    episodes: int,
    weights: list[np.ndarray],
    seed0: int,
    cfg: EnvConfig,
    device: torch.device,
) -> list[dict]:
    rows: list[dict] = []
    for w in weights:
        wv, wm = float(w[0]), float(w[1])
        fails = 0
        vars_ = []
        means_ = []
        isolated_ = []
        served_ = []

        for ep in range(episodes):
            rng = np.random.default_rng(seed0 + ep)
            env = IrrigationSchedulingEnv(
                base_nodes=base_nodes,
                act_i=act_i,
                act_j=act_j,
                n_pairs=n_pairs,
                group_table=group_table,
                descendants_mask=descendants_mask,
                cfg=cfg,
                rng=rng,
            )
            obs = env.reset()
            done = False
            fail = 0

            while not done:
                a, _ = greedy_action_dmoqn(net, env, obs, w, cfg, device)
                if a < 0:
                    fail = 1
                    break
                obs, r, done, info = env.step(a)

            if fail:
                fails += 1
                # still record service metrics available at termination/fail
                isolated_.append(int(env.isolated_count))
                served_.append(int(env.served_count))
            else:
                # terminal stats:
                v, m = env._objective_stats()  # pylint: disable=protected-access
                vars_.append(float(v))
                means_.append(float(m))
                isolated_.append(int(env.isolated_count))
                served_.append(int(env.served_count))

        row = {
            "w_var": wv,
            "w_mean": wm,
            "episodes": episodes,
            "fail_rate": fails / max(1, episodes),
            "var_mean": float(np.mean(vars_)) if vars_ else float("nan"),
            "mean_mean": float(np.mean(means_)) if means_ else float("nan"),
            "isolated_mean": float(np.mean(isolated_)) if isolated_ else float("nan"),
            "served_mean": float(np.mean(served_)) if served_ else float("nan"),
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", required=True)
    p.add_argument("--pipes", required=True)
    p.add_argument("--root", default="J0")
    p.add_argument("--H0", type=float, default=25.0)
    p.add_argument("--Hmin", type=float, default=0.0)

    p.add_argument("--no_fault_dir", required=True, help="directory containing best_model.pt from no-fault training")
    p.add_argument("--with_fault_dir", required=True, help="directory containing best_model.pt from fault training")
    p.add_argument("--out", required=True)

    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)

    # Weight evaluation set:
    p.add_argument("--grid_step", type=float, default=0.1)
    p.add_argument("--include_unseen_ratio", type=int, default=1)  # add w_var:w_mean = 5.3:4.7

    args = p.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    scenario_rel = tuple(np.linspace(0.8, 1.2, 3).tolist())

    cfg = EnvConfig(
        n_groups=30,
        q_lateral=0.012,
        scenario_k=len(scenario_rel),
        scenario_rel=scenario_rel,
        h0_mode="continuous",
        h0_rel_min=0.8,
        h0_rel_max=1.2,
        fault_enable=True,
        allow_last_single=True,
        use_anchor_pairing=True,
        infeasible_penalty=50.0,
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
        q_lateral=cfg.q_lateral,
        scenario_rel=list(cfg.scenario_rel),
    )
    group_table.precompute(verbose=True)

    ckpt_no_fault = Path(args.no_fault_dir) / "best_model.pt"
    ckpt_with_fault = Path(args.with_fault_dir) / "best_model.pt"
    if not ckpt_no_fault.exists():
        raise FileNotFoundError(f"Missing {ckpt_no_fault}")
    if not ckpt_with_fault.exists():
        raise FileNotFoundError(f"Missing {ckpt_with_fault}")

    net_A = load_net(ckpt_no_fault, n_nodes=len(base_nodes), device=device)
    net_B = load_net(ckpt_with_fault, n_nodes=len(base_nodes), device=device)

    # weights
    step = float(args.grid_step)
    ws = []
    vals = np.arange(step, 1.0 - step + 1e-9, step)
    for v in vals.tolist():
        ws.append(normalize_weights(v, 1.0 - v))
    if args.include_unseen_ratio:
        ws.append(normalize_weights(5.3, 4.7))

    rows_A = eval_model(
        net_A, group_table, base_nodes, act_i, act_j, n_pairs, descendants_mask,
        episodes=args.episodes, weights=ws, seed0=args.seed, cfg=cfg, device=device
    )
    rows_B = eval_model(
        net_B, group_table, base_nodes, act_i, act_j, n_pairs, descendants_mask,
        episodes=args.episodes, weights=ws, seed0=args.seed, cfg=cfg, device=device
    )

    write_csv(outdir / "fault_test_no_fault_train.csv", rows_A)
    write_csv(outdir / "fault_test_fault_train.csv", rows_B)

    # summary: compare A vs B weight-by-weight
    summary = []
    for ra, rb in zip(rows_A, rows_B):
        summary.append({
            "w_var": ra["w_var"],
            "w_mean": ra["w_mean"],
            "episodes": ra["episodes"],
            "A_fail_rate": ra["fail_rate"],
            "B_fail_rate": rb["fail_rate"],
            "A_var_mean": ra["var_mean"],
            "B_var_mean": rb["var_mean"],
            "A_mean_mean": ra["mean_mean"],
            "B_mean_mean": rb["mean_mean"],
            "A_isolated_mean": ra["isolated_mean"],
            "B_isolated_mean": rb["isolated_mean"],
            "A_served_mean": ra["served_mean"],
            "B_served_mean": rb["served_mean"],
        })
    write_csv(outdir / "fault_contrast_summary.csv", summary)

    print(f"[OK] Wrote results to: {outdir}")


if __name__ == "__main__":
    main()
