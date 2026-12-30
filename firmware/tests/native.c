/* native.c - runs the firmware code on a computer, so Python can test it.
 * Built by safebattery/native.py: cc -std=c99 -O2 -shared -fPIC
 */
#include <stdint.h>
#include "../controller.h"

float filter(const sb_config *c, float request_kw, float soc_reading, float step_h) {
    return sb_filter(c, request_kw, soc_reading, step_h);
}

/* ---- One year in one home with the complete firmware ---------------------- */

/* Returns the bill. `prices_ahead` holds 24 prices for every hour. */
double run_year(const sb_config *c, const float *net, const float *prices_ahead,
                const uint8_t *hour, int32_t hours, float *soc_log) {
    hb_home home = {{0.0f}, 0.0f, {0, 0, 0}, 0};
    double soc = 0.5, bill = 0.0;
    hb_learn(&home, hour[0], net[0]);
    home.seen[0] = home.seen[1] = home.seen[2] = 0;       /* the first hour is only a starting guess */
    home.last_error = 0.0f;
    for (int32_t t = 0; t < hours; t++) {
        const float *ahead = prices_ahead + 24 * t;
        const float action = hb_decide(&home, hour[t], ahead, (float)soc, c->capacity_kwh);
        const float request = hb_dispatch(c, action, net[t]);
        const float power = sb_filter(c, request, (float)soc, 1.0f);
        const double p = (double)power;
        soc += (p > 0 ? p * (double)c->charge_eff : p / (double)c->discharge_eff) / (double)c->capacity_kwh;
        const double drawn = (double)net[t] + p;
        if (drawn > 0) bill += drawn * (double)ahead[0];
        if (soc_log) soc_log[t] = (float)soc;
        hb_learn(&home, hour[t], net[t]);
    }
    return bill;
}

/* ---- Stress test: random batteries and random commands -------------------- */

static uint64_t rng_state;
static double uniform(double low, double high) {           /* xorshift64* */
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    const uint64_t r = rng_state * UINT64_C(2685821657736338717);
    return low + (high - low) * ((double)(r >> 11) / 9007199254740992.0);
}
static double extreme(double low, double high) {           /* often exactly at an end of the range */
    const double u = uniform(0, 1);
    return u < 0.25 ? low : (u < 0.5 ? high : uniform(low, high));
}

typedef struct {
    int64_t steps, outside;
    double worst;             /* largest distance from the range, in SOC */
} stress_result;

/* mode 0: no protection, 1: datasheet limits only, 2: safety filter */
stress_result stress(int64_t steps, uint64_t seed, int32_t mode) {
    stress_result r = {steps, 0, 0.0};
    rng_state = seed ? seed : 1;
    sb_config c = {0};
    double soc = 0.5, capacity = 1, in = 1, out = 1, step = 1;
    for (int64_t i = 0; i < steps; i++) {
        if (i % 1000 == 0) {                               /* a new battery every 1,000 steps */
            c.capacity_kwh = (float)uniform(1, 200);
            c.max_charge_kw = (float)(c.capacity_kwh * (float)uniform(0.1, 3));
            c.max_discharge_kw = (float)(c.capacity_kwh * (float)uniform(0.1, 3));
            c.charge_eff = (float)uniform(0.85, 1);
            c.discharge_eff = (float)uniform(0.85, 1);
            c.soc_min = (float)uniform(0, 0.3);
            c.soc_max = (float)uniform(0.7, 1);
            c.capacity_fade = (float)uniform(0, 0.4);
            c.efficiency_error = (float)uniform(0, 0.1);
            c.soc_error = (float)uniform(0, 0.08);
            const double e = (double)c.efficiency_error;
            capacity = (double)c.capacity_kwh * (1 - extreme(0, (double)c.capacity_fade));
            in = (double)c.charge_eff + extreme(-e, e);
            out = (double)c.discharge_eff + extreme(-e, e);
            if (in > 1) in = 1;
            if (out > 1) out = 1;
            step = extreme(1.0 / 3600, 1);                 /* one second to one hour */
            soc = uniform((double)c.soc_min, (double)c.soc_max);
        }
        double reading = soc + extreme(-(double)c.soc_error, (double)c.soc_error);
        if (reading < 0) reading = 0;
        if (reading > 1) reading = 1;
        const float request = (float)extreme(-3.0 * (double)c.max_discharge_kw, 3.0 * (double)c.max_charge_kw);
        float power = request;
        if (mode == 2) {
            power = sb_filter(&c, request, (float)reading, (float)step);
        } else {
            if (power > c.max_charge_kw) power = c.max_charge_kw;
            if (power < -c.max_discharge_kw) power = -c.max_discharge_kw;
        }
        if (mode == 1) {
            sb_config plain = c;
            plain.capacity_fade = plain.efficiency_error = plain.soc_error = 0.0f;
            power = sb_filter(&plain, request, (float)reading, (float)step);
        }
        const double p = (double)power;
        soc += step * (p > 0 ? p * in : p / out) / capacity;
        if (soc < 0) soc = 0;                              /* an empty or full cell stops by itself */
        if (soc > 1) soc = 1;
        double over = soc - (double)c.soc_max;
        if ((double)c.soc_min - soc > over) over = (double)c.soc_min - soc;
        if (over > 0) {
            r.outside++;
            if (over > r.worst) r.worst = over;
            soc = uniform((double)c.soc_min, (double)c.soc_max);   /* go on from inside the range */
        }
    }
    return r;
}
