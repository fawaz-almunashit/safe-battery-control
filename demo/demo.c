/* demo.c - one home for one year, for the page in this folder.
 *
 * The network and the filter are the unchanged firmware files. demo/build.py
 * compiles them to WebAssembly, and the page only draws the result.
 */
#include "../firmware/controller.h"

#define HOURS 8760
#define EXPORT(name) __attribute__((export_name(name)))

static float net[HOURS], price[HOURS], soc_log[HOURS], power_log[HOURS];
static uint8_t hour[HOURS];

EXPORT("net") float *net_address(void) { return net; }
EXPORT("price") float *price_address(void) { return price; }
EXPORT("hour") uint8_t *hour_address(void) { return hour; }
EXPORT("soc") float *soc_address(void) { return soc_log; }
EXPORT("power") float *power_address(void) { return power_log; }

/* What is known about the next 24 prices, as in safebattery/data.py. */
static void look_ahead(int32_t t, int32_t market, float ahead[HB_HOURS]) {
    const int32_t known = (hour[t] >= 13 ? 48 : 24) - hour[t];
    for (int32_t k = 0; k < HB_HOURS; k++) {
        int32_t i = t + k;
        if (market) {
            if (i > HOURS - 1) i = HOURS - 1;
            if (k >= known) i = i > 24 ? i - 24 : 0;
        } else if (i > HOURS - 1) {
            i -= 24;
        }
        ahead[k] = price[i];
    }
}

/* controller: 0 factory setting, 1 neural network, 2 random commands
 * protection: 0 none, 1 datasheet limits, 2 safety filter */
EXPORT("run") void run(int32_t market, int32_t controller, int32_t protection,
                       float capacity_lost, float efficiency_lost, float sensor_error) {
    const sb_config battery = {6.4f, 5.0f, 5.0f, 0.95f, 0.95f, 0.10f, 0.90f, 0.20f, 0.03f, 0.03f};
    sb_config limits = battery;
    if (protection == 1) limits.capacity_fade = limits.efficiency_error = limits.soc_error = 0.0f;

    /* The real battery, which the controller does not know. */
    const float capacity = battery.capacity_kwh * (1.0f - capacity_lost);
    const float in = battery.charge_eff - efficiency_lost, out = battery.discharge_eff - efficiency_lost;

    hb_home home = {{0.0f}, 0.0f, {0, 0, 0}, 0};
    hb_learn(&home, hour[0], net[0]);
    home.seen[0] = home.seen[1] = home.seen[2] = 0;       /* the first hour is only a starting guess */
    home.last_error = 0.0f;

    float soc = 0.5f;
    uint32_t random = 1;
    for (int32_t t = 0; t < HOURS; t++) {
        float reading = soc + sensor_error, ahead[HB_HOURS], request;
        reading = reading < 0.0f ? 0.0f : (reading > 1.0f ? 1.0f : reading);
        if (controller == 2) {
            random = random * 1664525u + 1013904223u;
            request = ((float)(random >> 8) / 8388608.0f - 1.0f) * battery.max_charge_kw;
        } else {
            look_ahead(t, market, ahead);
            const float action = controller ? hb_decide(&home, hour[t], ahead, reading, battery.capacity_kwh) : -1.0f;
            request = hb_dispatch(&battery, action, net[t]);
        }
        float power = protection ? sb_filter(&limits, request, reading, 1.0f) : request;

        /* A full cell cannot take more energy, and an empty one gives none. */
        const float most_in = (1.0f - soc) * capacity / in, most_out = soc * capacity * out;
        if (power > most_in) power = most_in;
        if (power < -most_out) power = -most_out;
        soc += (power > 0.0f ? power * in : power / out) / capacity;

        soc_log[t] = soc;
        power_log[t] = power;
        hb_learn(&home, hour[t], net[t]);
    }
}
