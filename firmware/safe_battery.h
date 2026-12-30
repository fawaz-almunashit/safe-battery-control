/* safe_battery.h - keeps a battery's state of charge (SOC) inside its limits.
 *
 * Put it between any controller and the battery:
 *
 *     float power = sb_filter(&config, requested_kw, soc_reading, step_h);
 *
 * Positive power charges, negative power discharges. The result is the safe
 * power closest to the request. docs/theory.md has the proof.
 *
 * C99, no libraries, no dynamic memory. MIT license.
 */
#ifndef SAFE_BATTERY_H
#define SAFE_BATTERY_H

typedef struct {
    /* From the datasheet */
    float capacity_kwh;
    float max_charge_kw;
    float max_discharge_kw;
    float charge_eff;        /* 0 to 1 */
    float discharge_eff;     /* 0 to 1 */
    float soc_min;           /* 0 to 1 */
    float soc_max;           /* 0 to 1 */
    /* Largest difference between the datasheet and the real battery */
    float capacity_fade;     /* 0.20: up to 20 % of the capacity is lost */
    float efficiency_error;  /* in each direction, absolute */
    float soc_error;         /* of the SOC reading, absolute */
} sb_config;

typedef struct {
    float charge_kw;
    float discharge_kw;
} sb_limits;

/* Covers the rounding of 32-bit floats: 0.0001 % of the capacity. */
#define SB_ROUNDING 1e-6f

/* False for NaN and infinity too, because every comparison with NaN is false. */
static inline int sb_between(float x, float low, float high) {
    return x >= low && x <= high;
}

static inline int sb_config_ok(const sb_config *c) {
    return sb_between(c->capacity_kwh, 1e-6f, 1e9f)
        && sb_between(c->max_charge_kw, 0.0f, 1e9f)
        && sb_between(c->max_discharge_kw, 0.0f, 1e9f)
        && sb_between(c->charge_eff, 0.01f, 1.0f)
        && sb_between(c->discharge_eff, 0.01f, 1.0f)
        && sb_between(c->soc_min, 0.0f, 1.0f)
        && sb_between(c->soc_max, c->soc_min, 1.0f)
        && sb_between(c->capacity_fade, 0.0f, 0.99f)
        && sb_between(c->efficiency_error, 0.0f, c->discharge_eff - 0.005f)
        && sb_between(c->soc_error, 0.0f, 1.0f);
}

/* Largest safe power in each direction for the next step of step_h hours. */
static inline sb_limits sb_get_limits(const sb_config *c, float soc_reading, float step_h) {
    sb_limits limit = {0.0f, 0.0f};
    /* A bad reading, a bad step or a bad configuration means: stay idle. */
    if (!sb_between(soc_reading, 0.0f, 1.0f) || !sb_between(step_h, 1e-6f, 1e3f) || !sb_config_ok(c))
        return limit;

    const float capacity = c->capacity_kwh * (1.0f - c->capacity_fade);
    float fastest_charge = c->charge_eff + c->efficiency_error;
    if (fastest_charge > 1.0f) fastest_charge = 1.0f;
    const float weakest_discharge = c->discharge_eff - c->efficiency_error;

    const float room = c->soc_max - c->soc_error - soc_reading - SB_ROUNDING;
    const float stored = soc_reading - c->soc_error - c->soc_min - SB_ROUNDING;
    if (room > 0.0f) {
        limit.charge_kw = room * capacity / (fastest_charge * step_h);
        if (limit.charge_kw > c->max_charge_kw) limit.charge_kw = c->max_charge_kw;
    }
    if (stored > 0.0f) {
        limit.discharge_kw = stored * capacity * weakest_discharge / step_h;
        if (limit.discharge_kw > c->max_discharge_kw) limit.discharge_kw = c->max_discharge_kw;
    }
    return limit;
}

/* The safe power closest to the request. */
static inline float sb_filter(const sb_config *c, float request_kw, float soc_reading, float step_h) {
    const sb_limits limit = sb_get_limits(c, soc_reading, step_h);
    if (request_kw != request_kw) return 0.0f;                 /* NaN */
    if (request_kw > limit.charge_kw) return limit.charge_kw;
    if (request_kw < -limit.discharge_kw) return -limit.discharge_kw;
    return request_kw;
}

#endif
