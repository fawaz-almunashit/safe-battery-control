"""What a controller may know before it decides: the past and the published prices.

The forecast is deliberately simple, so it fits in a small microcontroller. For
each hour of the day it keeps a running average of the net load, which is the
load minus the solar output.
"""

import numpy as np

SMOOTHING = 0.15         # weight of the newest day in the running average
HORIZON = 24             # hours
INPUTS = 2 + 2 * HORIZON  # SOC, last forecast error, net load ahead, prices ahead


def usual_day(net, hour, smoothing=SMOOTHING):
    """Running average of the net load for each hour of the day.

    `net` has the shape (homes, hours). Entry [i, t, h] of the result uses only
    values from before hour t.
    """
    homes, hours = net.shape
    average = np.repeat(net[:, :1], 24, axis=1)
    seen = np.zeros(24, dtype=bool)
    out = np.empty((homes, hours, 24), dtype=np.float32)
    for t in range(hours):
        out[:, t] = average
        h = hour[t]
        average[:, h] += (smoothing if seen[h] else 1.0) * (net[:, t] - average[:, h])
        seen[h] = True
    return out


def net_ahead(net, hour):
    """Forecast of the next 24 hours and the error of the last forecast.

    Returns arrays of the shapes (homes, hours, 24) and (homes, hours).
    """
    days = usual_day(net, hour)
    order = (hour[:, None] + np.arange(HORIZON)) % 24
    ahead = np.take_along_axis(days, np.broadcast_to(order, days.shape), axis=2)
    error = np.zeros(net.shape, dtype=np.float32)
    error[:, 1:] = (net - ahead[..., 0])[:, :-1]
    return ahead, error


def scale_prices(price_ahead):
    """Prices relative to their 24-hour mean, so the currency does not matter."""
    mean = np.maximum(price_ahead.mean(-1, keepdims=True), 1e-6)
    return np.clip(price_ahead / mean - 1, -2, 2)


def observe(soc, error, ahead, prices, capacity_kwh):
    """Inputs of the neural network, shape (homes, 50). `prices` are scaled."""
    return np.concatenate([
        soc[:, None],
        np.clip(error[:, None] / capacity_kwh, -2, 2),
        np.clip(ahead / capacity_kwh, -2, 2),
        np.broadcast_to(prices, (len(soc), HORIZON)),
    ], axis=1).astype(np.float32)
