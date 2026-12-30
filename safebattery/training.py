"""Reinforcement learning environment for Stable-Baselines3.

Many homes run side by side as arrays, which gives tens of thousands of
simulated hours per second on a laptop processor.
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from .battery import Battery
from .data import market_tariff, time_of_use_tariff
from .forecast import INPUTS, net_ahead, scale_prices
from .home import dispatch, grid_import
from .safety import Margins, SafetyFilter

EPISODE_HOURS = 24 * 14


def random_time_of_use(rng, hour):
    """A made-up tariff with one expensive block a day and sometimes a second one."""
    price = np.ones(len(hour))
    start, length = rng.integers(13, 21), rng.integers(2, 7)
    price[(hour - start) % 24 < length] = rng.uniform(1.2, 4.0)
    if rng.random() < 0.4:
        price[(hour - rng.integers(5, 9)) % 24 < rng.integers(2, 5)] = rng.uniform(1.1, 2.5)
    if rng.random() < 0.3:
        price[(hour - rng.integers(0, 3)) % 24 < rng.integers(3, 6)] = rng.uniform(0.5, 0.9)
    return time_of_use_tariff(price)


def random_market(rng, hour, market):
    """Real market prices, shifted by whole days and with a random grid fee."""
    shifted = np.roll(market, 24 * rng.integers(-20, 21))
    return market_tariff(shifted + rng.uniform(0.01, 0.15), hour)


class HomesEnv(VecEnv):
    """Each environment is one home with its own tariff, battery age and sensor error.

    The safety filter is part of the environment, so the agent learns with the
    same limits that protect the battery later.
    """

    def __init__(self, homes, market, count=64, battery=Battery(), margins=Margins(),
                 home_variants=8, tariffs=40, gamma=0.99, seed=0):
        self.battery, self.margins, self.gamma = battery, margins, gamma
        self.filter = SafetyFilter(battery, margins)
        self.rng = rng = np.random.default_rng(seed)

        # Each training home appears several times with a different size of load and solar array.
        size_load = rng.uniform(0.7, 1.3, (home_variants, len(homes.ids), 1))
        size_solar = rng.uniform(0.0, 1.4, (home_variants, len(homes.ids), 1))
        size_load[0] = size_solar[0] = 1.0
        self.net = (homes.load[None] * size_load - homes.solar[None] * size_solar).reshape(-1, len(homes.hour))
        ahead, error = net_ahead(self.net, homes.hour)
        self.ahead = np.clip(ahead / battery.capacity_kwh, -2, 2)
        self.last_error = np.clip(error / battery.capacity_kwh, -2, 2)

        pool = [
            random_market(rng, homes.hour, market) if i % 2 else random_time_of_use(rng, homes.hour)
            for i in range(tariffs)
        ]
        self.price = np.array([t.price / t.price.mean() for t in pool])
        self.price_ahead = np.array([scale_prices(t.ahead) for t in pool], dtype=np.float32)

        super().__init__(count, spaces.Box(-2, 2, (INPUTS,), np.float32), spaces.Box(-1, 1, (1,), np.float32))
        self.home, self.tariff, self.hour, self.age = (np.zeros(count, int) for _ in range(4))
        self.soc, self.error, self.capacity, self.eff_in, self.eff_out = (np.zeros(count) for _ in range(5))

    def _start(self, which):
        n, b, m, rng = len(which), self.battery, self.margins, self.rng
        self.home[which] = rng.integers(len(self.net), size=n)
        self.tariff[which] = rng.integers(len(self.price), size=n)
        self.hour[which] = rng.integers(24 * 7, self.net.shape[1] - EPISODE_HOURS - 1, size=n)
        self.age[which] = 0
        self.soc[which] = rng.uniform(b.soc_min, b.soc_max, n)
        self.error[which] = rng.uniform(-m.soc_error, m.soc_error, n)
        self.capacity[which] = b.capacity_kwh * (1 - rng.uniform(0, m.capacity_fade, n))
        drop = rng.uniform(0, m.efficiency_error, n)
        self.eff_in[which], self.eff_out[which] = b.charge_eff - drop, b.discharge_eff - drop

    def _reading(self):
        return np.clip(self.soc + self.error, 0, 1)

    def _observe(self):
        return np.concatenate([
            self._reading()[:, None],
            self.last_error[self.home, self.hour][:, None],
            self.ahead[self.home, self.hour],
            self.price_ahead[self.tariff, self.hour],
        ], axis=1).astype(np.float32)

    def reset(self):
        self._start(np.arange(self.num_envs))
        return self._observe()

    def step_async(self, actions):
        self.action = np.clip(actions[:, 0], -1, 1)

    def step_wait(self):
        net, price = self.net[self.home, self.hour], self.price[self.tariff, self.hour]
        request = dispatch(self.action, net, self.battery)
        power = self.filter.apply(request, self._reading(), 1.0)

        before = self.soc * self.capacity
        self.soc += (np.maximum(power, 0) * self.eff_in - np.maximum(-power, 0) / self.eff_out) / self.capacity
        after = self.soc * self.capacity
        saved = price * (np.maximum(net, 0) - grid_import(net, power))
        # Energy in the battery counts at the mean price. This shapes the reward
        # without changing which policy is best (Ng, Harada and Russell, 1999).
        reward = saved + self.gamma * after - before

        self.hour += 1
        self.age += 1
        done = self.age >= EPISODE_HOURS
        observation = self._observe()
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            which = np.flatnonzero(done)
            for i in which:
                # The year goes on after an episode, so its end is not a real end.
                infos[i] = {"TimeLimit.truncated": True, "terminal_observation": observation[i].copy()}
            self._start(which)
            observation[which] = self._observe()[which]
        return observation, reward.astype(np.float32), done, infos

    # The rest of the VecEnv interface is not needed here.
    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name, None)] * self.num_envs

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper, indices=None):
        return [False] * self.num_envs
