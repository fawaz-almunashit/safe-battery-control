"""One year of hourly data from 17 real homes, and two real electricity prices.

Homes: CityLearn Challenge 2022 dataset, Fontana, California, August 2016 to
July 2017. Prices: the time-of-use tariff of the same dataset, and the hourly
Iberian day-ahead market prices of 2023 and 2024 that ship with CityLearn.
`scripts/download_data.py` builds `data/homes.npz`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "homes.npz"

# Every third home is kept for the final results, and no training ever sees it.
TEST_HOMES = (3, 6, 9, 12, 15)
VALIDATION_HOMES = (2, 8, 14)
TRAIN_HOMES = tuple(h for h in range(1, 18) if h not in TEST_HOMES + VALIDATION_HOMES)

GRID_FEE = 0.07          # EUR per kWh added to the market price for grid and taxes
AUCTION_HOUR = 13        # from this hour on, the market prices of tomorrow are known
HORIZON = 24


@dataclass(frozen=True)
class Homes:
    ids: tuple            # home numbers, 1 to 17
    load: np.ndarray      # kWh in each hour, shape (homes, hours)
    solar: np.ndarray     # kWh in each hour, shape (homes, hours)
    hour: np.ndarray      # start of the hour, 0 to 23

    def select(self, ids):
        rows = [self.ids.index(i) for i in ids]
        return Homes(tuple(ids), self.load[rows], self.solar[rows], self.hour)

    @property
    def net(self):
        """Load minus solar: positive needs energy, negative is surplus."""
        return self.load - self.solar


@dataclass(frozen=True)
class Tariff:
    name: str
    currency: str
    price: np.ndarray     # per kWh, shape (hours,)
    ahead: np.ndarray     # what is known about the next 24 hours, shape (hours, 24)


def time_of_use_tariff(price, name="Time of use, California", currency="USD"):
    """A published tariff: all prices are known in advance."""
    padded = np.concatenate([price, price[-HORIZON:]])
    ahead = np.lib.stride_tricks.sliding_window_view(padded, HORIZON)[: len(price)].copy()
    return Tariff(name, currency, price, ahead)


def market_tariff(price, hour, name="Hourly market price, Iberia", currency="EUR"):
    """Day-ahead prices: tomorrow is unknown until the auction at midday.

    An hour that is not yet known gets the price of the same hour one day before.
    """
    n = len(price)
    index = np.minimum(np.arange(n)[:, None] + np.arange(HORIZON), n - 1)
    hours_known = np.where(hour >= AUCTION_HOUR, 48, 24) - hour
    unknown = np.arange(HORIZON) >= hours_known[:, None]
    return Tariff(name, currency, price, price[np.where(unknown, np.maximum(index - 24, 0), index)])


def load_homes(path=DATA_FILE):
    with np.load(path) as d:
        return Homes(
            tuple(int(i) for i in d["ids"]),
            d["load"].astype(np.float64), d["solar"].astype(np.float64), d["hour"].astype(int),
        )


def load_tariffs(path=DATA_FILE):
    """The two tariffs of the final results: (time of use, market prices of 2024)."""
    with np.load(path) as d:
        return (
            time_of_use_tariff(d["price_time_of_use"].astype(np.float64)),
            market_tariff(d["price_market_2024"].astype(np.float64) + GRID_FEE, d["hour"].astype(int)),
        )


def load_market_2023(path=DATA_FILE):
    """Market prices for training, without the grid fee."""
    with np.load(path) as d:
        return d["price_market_2023"].astype(np.float64)
