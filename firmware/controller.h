/* controller.h - the complete hourly controller for a home battery.
 *
 * Once per hour:
 *     hb_learn(&home, last_hour, net_kwh);                  load minus solar of the last hour
 *     action = hb_decide(&home, hour, price_ahead, soc, capacity_kwh);   neural network
 * As often as the meter is read:
 *     request = hb_dispatch(&config, action, net_kw);
 *     power = sb_filter(&config, request, soc, step_h);     safety filter
 *
 * C99, no dynamic memory. MIT license.
 */
#ifndef CONTROLLER_H
#define CONTROLLER_H

#include "policy.h"
#include "safe_battery.h"

#define HB_HOURS 24
#define HB_SMOOTHING 0.15f   /* weight of the newest day in the running average */

/* Everything the controller remembers. */
typedef struct {
    float usual[HB_HOURS];   /* usual net load in each hour of the day, kWh */
    float last_error;        /* last hour: measured minus expected, kWh */
    uint8_t seen[3];         /* one bit per hour: has it been measured yet? */
    uint8_t started;
} hb_home;

static inline void hb_learn(hb_home *h, uint8_t hour, float net_kwh) {
    if (!h->started) {
        for (uint8_t i = 0; i < HB_HOURS; i++) h->usual[i] = net_kwh;
        h->started = 1;
    }
    const uint8_t bit = (uint8_t)(1u << (hour & 7u));
    const float weight = (h->seen[hour >> 3] & bit) ? HB_SMOOTHING : 1.0f;
    h->last_error = net_kwh - h->usual[hour];
    h->usual[hour] += weight * h->last_error;
    h->seen[hour >> 3] = (uint8_t)(h->seen[hour >> 3] | bit);
}

static inline float hb_clip2(float x) {
    return x > 2.0f ? 2.0f : (x < -2.0f ? -2.0f : x);
}

/* The inputs of the network, in the order of safebattery/forecast.py. */
static inline void hb_observe(const hb_home *h, uint8_t hour, const float price_ahead[HB_HOURS],
                              float soc, float capacity_kwh, float in[SB_POLICY_INPUTS]) {
    float mean = 0.0f;
    for (uint8_t k = 0; k < HB_HOURS; k++) mean += price_ahead[k];
    mean /= (float)HB_HOURS;
    if (mean < 1e-6f) mean = 1e-6f;

    in[0] = soc;
    in[1] = hb_clip2(h->last_error / capacity_kwh);
    for (uint8_t k = 0; k < HB_HOURS; k++) {
        in[2 + k] = hb_clip2(h->usual[(hour + k) % HB_HOURS] / capacity_kwh);
        in[2 + HB_HOURS + k] = hb_clip2(price_ahead[k] / mean - 1.0f);
    }
}

/* Decision for the next hour: -1 supplies the home, 0 waits, 1 charges from the grid. */
static inline float hb_decide(const hb_home *h, uint8_t hour, const float price_ahead[HB_HOURS],
                              float soc, float capacity_kwh) {
    float in[SB_POLICY_INPUTS];
    hb_observe(h, hour, price_ahead, soc, capacity_kwh, in);
    return sb_policy(in);
}

/* Decision and measured net load (load minus solar) to a power request in kW.
 * Solar surplus always charges first, and the battery never exports. */
static inline float hb_dispatch(const sb_config *c, float action, float net_kw) {
    const float from_grid = action > 0.0f ? action * c->max_charge_kw : 0.0f;
    if (net_kw < 0.0f) return -net_kw > from_grid ? -net_kw : from_grid;
    if (action > 0.0f) return from_grid;
    const float most = -action * c->max_discharge_kw;
    return -(net_kw < most ? net_kw : most);
}

#endif
