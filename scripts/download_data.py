"""Build data/homes.npz from the public CityLearn datasets.

Usage: python scripts/download_data.py [folder with a CityLearn checkout]
Without a folder, the files are downloaded from GitHub.
"""

import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "be5bbd41e8a82a46d346d1dc5829ef291c9e31b0"
BASE = f"https://raw.githubusercontent.com/intelligent-environments-lab/CityLearn/{COMMIT}/"
HOMES = "data/datasets/citylearn_challenge_2022_phase_all/"
MARKET = "data/datasets/pt_rec_4/shared/pricing_omie.parquet"
TARGET = Path(__file__).resolve().parents[1] / "data" / "homes.npz"


def read(name, folder):
    if folder:
        return io.BytesIO((Path(folder) / name).read_bytes())
    with urllib.request.urlopen(BASE + name) as response:
        return io.BytesIO(response.read())


def market_year(prices, year):
    """Hourly prices of one year, rearranged to run from August to July like the homes."""
    prices = prices[prices.index.year == year].resample("h").mean()
    prices = prices[~((prices.index.month == 2) & (prices.index.day == 29))]
    from_august = prices.index.month >= 8
    return np.concatenate([prices[from_august], prices[~from_august]])


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    buildings = json.load(read(HOMES + "schema.json", folder))["buildings"]
    load, solar = [], []
    for home in range(1, 18):
        table = pd.read_csv(read(f"{HOMES}Building_{home}.csv", folder))
        panels_kw = buildings[f"Building_{home}"]["pv"]["attributes"]["nominal_power"]
        load.append(table["non_shiftable_load"])
        solar.append(table["solar_generation"] / 1000 * panels_kw)  # W per kW of panels

    market = pd.read_parquet(read(MARKET, folder))["electricity_pricing"]
    market.index = pd.date_range("2023-01-01", periods=len(market), freq="15min")

    np.savez_compressed(
        TARGET,
        ids=np.arange(1, 18, dtype=np.int16),
        load=np.array(load, dtype=np.float32),
        solar=np.array(solar, dtype=np.float32),
        hour=(table["hour"] % 24).to_numpy(np.int8),
        price_time_of_use=pd.read_csv(read(HOMES + "pricing.csv", folder))["electricity_pricing"].to_numpy(np.float32),
        price_market_2023=market_year(market, 2023).astype(np.float32),
        price_market_2024=market_year(market, 2024).astype(np.float32),
    )
    print(f"{TARGET.name}: {TARGET.stat().st_size / 1024:.0f} KB, 17 homes, {len(table):,} hours")


if __name__ == "__main__":
    main()
