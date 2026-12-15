"""Empirical benchmark: Physics-FSM+CV Agent vs. PyTorch Policy-Gradient RL.

Runs in the offline physics-consistent Virtual SEM practice environment
(`OfflinePracticeSession`) across randomized misaligned defect tasks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sem_defect_hunt import (  # noqa: E402
    CoarseExplorer,
    ColumnCalibrator,
    DefectDetector,
    DefectHuntAgent,
    HuntConfig,
)
from sem_defect_hunt.offline_env import OfflinePracticeSession, sample_random_task  # noqa: E402


def run_fsm_cv_benchmark(n_episodes: int = 24, seed: int = 42) -> dict[str, object]:
    """Evaluate our zero-shot deterministic Physics-FSM + CV agent (V2)."""
    rng = np.random.default_rng(seed)
    cal = ColumnCalibrator(fast_res="256x192", fast_dwell_s=1e-6, focus_span_m=0.45e-3, golden_iters=7)
    det = DefectDetector(min_pitch_px=4, edge_margin_px=48, smooth_sigma=12.0)
    agent = DefectHuntAgent(
        config=HuntConfig(
            coarse_mag=450.0,
            mid_mag=2000.0,
            coarse_res="512x384",
            coarse_dwell_s=0.5e-6,
            verify_mag=4200.0,
            verify_res="512x384",
            verify_dwell_s=2e-6,
            top_k_candidates=3,
            min_coarse_score=3.0,
            max_search_tiles=81,
            high_mag_focus=True,
        ),
        calibrator=cal,
        explorer=CoarseExplorer(overlap=0.25),
        detector=det,
    )

    records = []
    t_wall0 = time.perf_counter()
    for ep in range(n_episodes):
        kind = ("periodic_grating", "cpu_grid", "isolated_particle")[ep % 3]
        spec = sample_random_task(rng, kind=kind)
        sess = OfflinePracticeSession(spec, seed=1000 + ep)
        res = agent.run_locate_task(sess, brief=spec.brief)
        resp = res.submission_response or {"correct": False, "score": 0.0, "error_m": 1e-3, "q": 0.0}
        rec = {
            "episode": ep,
            "kind": kind,
            "submitted": res.submitted,
            "correct": bool(resp.get("correct", False)),
            "score": float(resp.get("score", 0.0)),
            "q": float(resp.get("q", 0.0)),
            "error_um": float(resp.get("error_m", 1e-3)) * 1e6,
            "sim_time_s": float(sess.sim_time_s),
            "frames": int(sess.frames),
            "actions": int(sess.actions),
            "touch_alarms": int(sess.touch_alarms),
            "reason": str(resp.get("reason", "none")),
        }
        print(
            f"  ep {ep+1:2d}/{n_episodes} [{kind:17s}] ok={str(rec['correct']):5s} "
            f"score={rec['score']:6.1f} err={rec['error_um']:5.2f}um t={rec['sim_time_s']:5.1f}s "
            f"frames={rec['frames']:3d} ({rec['reason']})",
            flush=True,
        )
        records.append(rec)

    wall_s = time.perf_counter() - t_wall0
    return {
        "n_episodes": n_episodes,
        "training_episodes_required": 0,
        "wall_time_s": round(wall_s, 3),
        "success_rate": round(float(np.mean([r["correct"] for r in records])), 3),
        "mean_score": round(float(np.mean([r["score"] for r in records])), 2),
        "mean_sim_time_s": round(float(np.mean([r["sim_time_s"] for r in records])), 2),
        "mean_frames": round(float(np.mean([r["frames"] for r in records])), 1),
        "mean_error_um": round(float(np.mean([r["error_um"] for r in records])), 2),
        "records": records,
    }


class _CompactRLPolicy(nn.Module):
    """Lightweight CNN + MLP Actor-Critic matching TwinEnv Dict inputs."""

    def __init__(self, readout_dim: int = 8) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(32 * 16 + readout_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        # Continuous deltas: [d_stageX, d_stageY, d_focus, d_mag] in [-1, 1] + submit logit
        self.mu_head = nn.Linear(64, 4)
        self.log_std = nn.Parameter(torch.full((4,), -0.7))
        self.submit_head = nn.Linear(64, 2)
        self.value_head = nn.Linear(64, 1)

    def forward(self, img_t: torch.Tensor, ro_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = torch.cat([self.cnn(img_t), ro_t], dim=-1)
        h = self.mlp(feat)
        mu = torch.tanh(self.mu_head(h))
        sub_logits = self.submit_head(h)
        val = self.value_head(h).squeeze(-1)
        return mu, sub_logits, val


def _obs_to_tensors(frame: np.ndarray, ro: dict[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    # Downsample to 64x48 normalized [0, 1] as RL policy input
    step_y = max(1, frame.shape[0] // 48)
    step_x = max(1, frame.shape[1] // 64)
    small = frame[::step_y, ::step_x].astype(np.float32) / 255.0
    img_t = torch.from_numpy(small).unsqueeze(0).unsqueeze(0)
    ro_vec = np.array([
        float(ro["stage"]["x"]) / 600e-6,
        float(ro["stage"]["y"]) / 600e-6,
        (float(ro["focus"]) - 0.010) / 1e-3,
        np.log10(max(100.0, float(ro["mag"]))) / 5.0,
        float(ro["stigX"]),
        float(ro["stigY"]),
        float(ro["t"]) / 300.0,
        float(ro["hfw"]) / 1e-3,
    ], dtype=np.float32)
    ro_t = torch.from_numpy(ro_vec).unsqueeze(0)
    return img_t, ro_t


def run_rl_benchmark(
    n_train_episodes: int = 300,
    max_steps: int = 30,
    shaped_reward: bool = False,
    seed: int = 7,
) -> dict[str, object]:
    """Train a PyTorch Actor-Critic RL agent from scratch on OfflinePracticeSession."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = _CompactRLPolicy()
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)

    total_frames = 0
    total_sim_s = 0.0
    curve = []
    t_wall0 = time.perf_counter()

    for ep in range(n_train_episodes):
        spec = sample_random_task(rng, kind="isolated_particle")
        sess = OfflinePracticeSession(spec, seed=5000 + ep)
        sess.set(res="128x96", dwell=1e-6)
        frame, ro = sess.acquire()
        total_frames += 1

        log_probs = []
        values = []
        rewards = []
        prev_dist = float(np.hypot(ro["stage"]["x"] - spec.target_x_m, ro["stage"]["y"] - spec.target_y_m))
        ep_success = False
        ep_score = 0.0

        for step in range(max_steps):
            img_t, ro_t = _obs_to_tensors(frame, ro)
            mu, sub_logits, val = policy(img_t, ro_t)
            std = torch.exp(policy.log_std).clamp(0.05, 0.8)
            dist_cont = torch.distributions.Normal(mu.squeeze(0), std)
            act_cont = dist_cont.sample()
            dist_sub = torch.distributions.Categorical(logits=sub_logits.squeeze(0))
            act_sub = dist_sub.sample()

            lp = dist_cont.log_prob(act_cont).sum() + dist_sub.log_prob(act_sub)
            log_probs.append(lp)
            values.append(val.squeeze(0))

            a = act_cont.detach().numpy()
            if int(act_sub.item()) == 1:
                resp = sess.submit()
                if resp["correct"]:
                    r = float(resp["score"]) / 1000.0
                    ep_success = True
                    ep_score = float(resp["score"])
                    rewards.append(r)
                    break
                else:
                    rewards.append(-0.15)
            else:
                hfw = float(ro["hfw"])
                new_x = float(ro["stage"]["x"]) + float(np.clip(a[0], -1.0, 1.0)) * 0.5 * hfw
                new_y = float(ro["stage"]["y"]) + float(np.clip(a[1], -1.0, 1.0)) * 0.5 * hfw
                new_f = float(ro["focus"]) + float(np.clip(a[2], -1.0, 1.0)) * 1.5e-4
                new_m = float(ro["mag"]) * (2.0 ** float(np.clip(a[3], -1.0, 1.0)))
                sess.set(stageX=new_x, stageY=new_y, focus=new_f, mag=new_m)
                frame, ro = sess.acquire()
                total_frames += 1

                if shaped_reward:
                    cur_dist = float(np.hypot(ro["stage"]["x"] - spec.target_x_m, ro["stage"]["y"] - spec.target_y_m))
                    r = (prev_dist - cur_dist) / 1e-4 - 0.01
                    prev_dist = cur_dist
                else:
                    # True TwinEnv sparse reward: small step cost only
                    r = -0.01
                rewards.append(r)

        total_sim_s += sess.sim_time_s
        # Advantage Actor-Critic update
        returns = []
        g = 0.0
        for r in reversed(rewards):
            g = r + 0.98 * g
            returns.insert(0, g)
        ret_t = torch.tensor(returns, dtype=torch.float32)
        val_t = torch.stack(values)
        lp_t = torch.stack(log_probs)
        adv = ret_t - val_t.detach()
        loss = -(lp_t * adv).mean() + 0.5 * nn.functional.mse_loss(val_t, ret_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        curve.append({"episode": ep + 1, "success": int(ep_success), "score": ep_score, "frames": total_frames})

    wall_s = time.perf_counter() - t_wall0
    last_50 = curve[-50:]
    # At real server max 1 sandbox/op (~5-15 steps/s incl. scan+HTTP), compute real server hours
    est_server_hours_at_10fps = total_frames / (10.0 * 3600.0)
    return {
        "mode": "RL (Shaped Dense Oracle)" if shaped_reward else "RL (Sparse TwinEnv Default)",
        "n_train_episodes": n_train_episodes,
        "total_frames_consumed": total_frames,
        "wall_time_s": round(wall_s, 2),
        "est_server_hours_1_env_10fps": round(est_server_hours_at_10fps, 2),
        "final_50ep_success_rate": round(float(np.mean([c["success"] for c in last_50])), 3),
        "final_50ep_mean_score": round(float(np.mean([c["score"] for c in last_50])), 2),
        "curve": curve,
    }


def main() -> None:
    print("Running Deterministic Physics-FSM + CV Benchmark (15 randomized episodes)...", flush=True)
    fsm_res = run_fsm_cv_benchmark(n_episodes=15)
    print(
        f"FSM+CV: success={fsm_res['success_rate']*100:.1f}%, "
        f"mean_score={fsm_res['mean_score']:.1f}, "
        f"mean_sim_t={fsm_res['mean_sim_time_s']:.1f}s, "
        f"mean_frames={fsm_res['mean_frames']:.1f}, "
        f"mean_err={fsm_res['mean_error_um']:.2f} um",
        flush=True,
    )
    # Print failure diagnostics if any
    fails = [r for r in fsm_res["records"] if not r["correct"]]
    for f in fails[:6]:
        print("  FSM miss:", f, flush=True)

    print("\nRunning PyTorch RL (Sparse TwinEnv Reward, 150 episodes)...", flush=True)
    rl_sparse = run_rl_benchmark(n_train_episodes=150, shaped_reward=False)
    print(
        f"RL Sparse: 150 eps ({rl_sparse['total_frames_consumed']} frames, "
        f"~{rl_sparse['est_server_hours_1_env_10fps']:.2f} server hrs @10fps) -> "
        f"last-50 success={rl_sparse['final_50ep_success_rate']*100:.1f}%, "
        f"mean_score={rl_sparse['final_50ep_mean_score']:.1f}",
        flush=True,
    )

    print("\nRunning PyTorch RL (Dense Oracle Shaping, 150 episodes)...", flush=True)
    rl_dense = run_rl_benchmark(n_train_episodes=150, shaped_reward=True)
    print(
        f"RL Shaped: 150 eps ({rl_dense['total_frames_consumed']} frames, "
        f"~{rl_dense['est_server_hours_1_env_10fps']:.2f} server hrs @10fps) -> "
        f"last-50 success={rl_dense['final_50ep_success_rate']*100:.1f}%, "
        f"mean_score={rl_dense['final_50ep_mean_score']:.1f}",
        flush=True,
    )

    out = {
        "fsm_cv": fsm_res,
        "rl_sparse": rl_sparse,
        "rl_shaped": rl_dense,
    }
    out_path = REPO_ROOT / "outputs" / "benchmark_rl_vs_fsm.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
