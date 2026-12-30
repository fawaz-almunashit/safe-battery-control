"""The simulation: energy adds up, nothing looks into the future, nothing beats the optimum."""

import dataclasses

import numpy as np
import pytest

from safebattery import controllers
from safebattery.battery import Battery
from safebattery.data import (TEST_HOMES, TRAIN_HOMES, VALIDATION_HOMES, Homes, load_homes, load_tariffs,
                              market_tariff, time_of_use_tariff)
from safebattery.forecast import net_ahead
from safebattery.home import dispatch, simulate
from safebattery.optimum import lowest_cost
from safebattery.policy import Policy
from safebattery.safety import SafetyFilter

HOURS = 24 * 60


@pytest.fixture(scope="module")
def homes():
    h = load_homes()
    return Homes(h.ids, h.load[:, :HOURS], h.solar[:, :HOURS], h.hour[:HOURS]).select((3, 6, 15))


@pytest.fixture(scope="module", params=[0, 1], ids=["time of use", "market"])
def tariff(request):
    t = load_tariffs()[request.param]
    return dataclasses.replace(t, price=t.price[:HOURS], ahead=t.ahead[:HOURS])


def every_controller(homes, tariff):
    yield controllers.self_consumption(homes, tariff)
    yield controllers.price_rule(homes, tariff)
    yield controllers.predictive(homes, tariff)
    yield controllers.neural(homes, tariff, Policy.load())


def test_energy_adds_up(homes, tariff):
    battery = Battery()
    run = simulate(homes, tariff, controllers.neural(homes, tariff, Policy.load()), SafetyFilter().apply)
    unused = homes.solar + run.imported - homes.load - run.power
    assert (unused > -1e-9).all()                                  # nothing appears from nowhere
    assert (np.minimum(unused, run.imported) < 1e-9).all()         # no buying while solar is wasted
    stored = run.soc[:, -1] * battery.capacity_kwh - 0.5 * battery.capacity_kwh
    flow = np.where(run.power > 0, run.power * battery.charge_eff, run.power / battery.discharge_eff)
    assert flow.sum(1) == pytest.approx(stored)


def test_no_controller_beats_the_optimum(homes, tariff):
    best = np.array([lowest_cost(net, tariff.price) for net in homes.net])
    for controller in every_controller(homes, tariff):
        assert (simulate(homes, tariff, controller, SafetyFilter().apply).cost >= best - 1e-6).all()


def test_every_controller_saves_money(homes, tariff):
    without = np.maximum(homes.net, 0) @ tariff.price
    for controller in every_controller(homes, tariff):
        assert simulate(homes, tariff, controller, SafetyFilter().apply).cost.sum() < without.sum()


def test_the_battery_never_exports(homes):
    for action in (-1.0, -0.3, 0.0, 0.4, 1.0):
        power = dispatch(np.full(homes.net.shape, action), homes.net, Battery())
        assert (power >= -np.maximum(homes.net, 0) - 1e-12).all()


def test_forecasts_use_only_the_past(homes):
    changed = homes.net.copy()
    changed[:, 700:] += 5
    for before, after in zip(net_ahead(homes.net, homes.hour), net_ahead(changed, homes.hour)):
        assert (before[:, :701] == after[:, :701]).all()
        assert (before[:, 701:] != after[:, 701:]).any()


def test_market_prices_of_tomorrow_are_unknown_until_the_auction():
    hour = np.arange(24 * 5) % 24
    price = np.arange(24 * 5, dtype=float)
    changed = price.copy()
    changed[48:] += 100                                            # the third day changes
    a, b = market_tariff(price, hour).ahead, market_tariff(changed, hour).ahead
    assert (a[:24 + 13] == b[:24 + 13]).all()                      # up to 12:00 on the second day
    assert (a[24 + 13] != b[24 + 13]).any()                        # known from 13:00


def test_time_of_use_prices_are_published():
    price = np.arange(100, dtype=float)
    assert (time_of_use_tariff(price).ahead[10] == price[10:34]).all()


def test_the_three_groups_of_homes_do_not_overlap():
    assert sorted(TEST_HOMES + TRAIN_HOMES + VALIDATION_HOMES) == list(range(1, 18))
