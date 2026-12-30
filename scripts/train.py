"""Train the neural network and keep the one that does best on the validation homes.

Usage: python scripts/train.py [--seeds 5] [--steps 8000000] [--workers 2]
Needs: pip install -r requirements-train.txt
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safebattery.battery import Battery  # noqa: E402
from safebattery.controllers import neural  # noqa: E402
from safebattery.data import TRAIN_HOMES, VALIDATION_HOMES, load_homes, load_market_2023, load_tariffs  # noqa: E402
from safebattery.home import simulate  # noqa: E402
from safebattery.optimum import lowest_cost  # noqa: E402
from safebattery.policy import Policy  # noqa: E402
from safebattery.safety import SafetyFilter  # noqa: E402
from safebattery.training import HomesEnv  # noqa: E402

LEARNING_RATE = 7e-4
HOMES_AT_ONCE = 64
SETTINGS = dict(
    n_steps=256, batch_size=2048, n_epochs=6, gamma=0.99, gae_lambda=0.95,
    clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
)
NETWORK = dict(net_arch=dict(pi=[64, 64], vf=[128, 128]), log_std_init=-0.7)


def score(homes, policy, battery=Battery()):
    """Share of the best possible saving, averaged over the homes, for each tariff."""
    shares = {}
    for tariff in load_tariffs():
        without = np.maximum(homes.net, 0) @ tariff.price
        best = np.array([lowest_cost(net, tariff.price, battery) for net in homes.net])
        bill = simulate(homes, tariff, neural(homes, tariff, policy, battery), SafetyFilter(battery).apply, battery).cost
        shares[tariff.name] = round(float((without - bill).sum() / (without - best).sum()), 4)
    return shares


def train(job):
    seed, steps = job
    torch.set_num_threads(1)
    start = time.time()
    homes = load_homes()
    model = PPO(
        "MlpPolicy", HomesEnv(homes.select(TRAIN_HOMES), load_market_2023(), HOMES_AT_ONCE, seed=seed),
        seed=seed, device="cpu", learning_rate=lambda left: 1e-5 + LEARNING_RATE * left,
        policy_kwargs=NETWORK, **SETTINGS,
    )
    model.learn(steps)
    policy = Policy.from_sb3(model)
    policy.save(ROOT / "models" / f"seed_{seed}.npz")
    run = {
        "seed": seed,
        "training_homes": score(homes.select(TRAIN_HOMES), policy),
        "validation_homes": score(homes.select(VALIDATION_HOMES), policy),
        "minutes": round((time.time() - start) / 60, 1),
    }
    print(run, flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=8_000_000, help="simulated hours for each network")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(train, [(seed, args.steps) for seed in range(1, args.seeds + 1)]))
    best = max(runs, key=lambda r: sum(r["validation_homes"].values()))
    policy = Policy.load(ROOT / "models" / f"seed_{best['seed']}.npz")
    policy.save()
    report = {
        "chosen_seed": best["seed"], "parameters": policy.parameters, "steps_per_seed": args.steps, "runs": runs,
        "settings": SETTINGS | {"learning_rate": f"{LEARNING_RATE} falling linearly to 0.00001", "homes_at_once": HOMES_AT_ONCE},
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__.split("+")[0],
        },
    }
    (ROOT / "models" / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Chosen: seed {best['seed']}")


if __name__ == "__main__":
    main()
