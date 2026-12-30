/* bench_uno.c - measures the firmware on an Arduino Uno (ATmega328P, 16 MHz).
 *
 *     sh firmware/tests/bench_uno.sh
 *
 * builds it with avr-gcc and runs it in simavr, a cycle-accurate simulator.
 * The same program can be flashed to a real board. It prints at 115200 baud.
 */
#include <avr/interrupt.h>
#include <avr/io.h>
#include <avr/sleep.h>
#include <stdio.h>
#include <stdlib.h>
#include "../controller.h"

static volatile uint16_t overflows;
ISR(TIMER1_OVF_vect) { overflows++; }

static void timer_start(void) {
    TCCR1B = 0;
    TCNT1 = 0;
    overflows = 0;
    TIFR1 = _BV(TOV1);
    TCCR1B = _BV(CS10);                       /* one count per clock cycle */
}

static uint32_t timer_stop(void) {
    cli();
    const uint16_t low = TCNT1;               /* read while it runs */
    uint16_t high = overflows;
    if ((TIFR1 & _BV(TOV1)) && low < 0x8000u) high++;
    TCCR1B = 0;
    TIFR1 = _BV(TOV1);
    sei();
    return ((uint32_t)high << 16) | low;
}

static int put(char c, FILE *stream) {
    (void)stream;
    while (!(UCSR0A & _BV(UDRE0))) {}
    UDR0 = (uint8_t)c;
    return 0;
}
static FILE serial = FDEV_SETUP_STREAM(put, NULL, _FDEV_SETUP_WRITE);

/* Free memory is painted at the start, so the deepest use of the stack shows later. */
extern uint8_t _end;
static void paint(void) {
    uint8_t *p = &_end;
    while (p < (uint8_t *)SP - 16) *p++ = 0xA5;
}
static uint16_t untouched(void) {
    const uint8_t *p = &_end;
    while (*p == 0xA5 && p < (const uint8_t *)RAMEND) p++;
    return (uint16_t)(p - &_end);
}

static void report(const char *name, uint32_t cycles) {
    printf("%s: %lu cycles, %lu us\n", name, (unsigned long)cycles, (unsigned long)(cycles / 16));
}

static hb_home home;
static float prices[HB_HOURS];
static const sb_config battery = {6.4f, 5.0f, 5.0f, 0.95f, 0.95f, 0.10f, 0.90f, 0.20f, 0.03f, 0.03f};

int main(void) {
    paint();
    UBRR0 = 8;                                /* 115200 baud at 16 MHz */
    UCSR0A = 0;
    UCSR0B = _BV(TXEN0);
    stdout = &serial;
    TIMSK1 = _BV(TOIE1);
    sei();

    /* One made-up day: sun at noon, cooking in the evening, expensive from 16 to 20. */
    for (uint8_t h = 0; h < HB_HOURS; h++) {
        const float x = (float)h;
        const float sun = (h > 6 && h < 18) ? 0.1f * (x - 6.0f) * (18.0f - x) : 0.0f;
        hb_learn(&home, h, ((h > 16 && h < 22) ? 2.0f : 0.6f) - sun);
    }
    uint32_t slowest_decide = 0, slowest_filter = 0, cycles;
    volatile float power = 0.0f;
    float soc = 0.5f;
    for (uint8_t h = 0; h < HB_HOURS; h++) {
        for (uint8_t k = 0; k < HB_HOURS; k++) {
            const uint8_t at = (uint8_t)((h + k) % HB_HOURS);
            prices[k] = (at >= 16 && at <= 20) ? 0.50f : 0.21f;
        }
        timer_start();
        const float action = hb_decide(&home, h, prices, soc, battery.capacity_kwh);
        cycles = timer_stop();
        if (cycles > slowest_decide) slowest_decide = cycles;

        const float request = hb_dispatch(&battery, action, home.usual[h]);
        timer_start();
        power = sb_filter(&battery, request, soc, 1.0f);
        cycles = timer_stop();
        if (cycles > slowest_filter) slowest_filter = cycles;

        soc += (power > 0.0f ? power * battery.charge_eff : power / battery.discharge_eff) / battery.capacity_kwh;
        printf("%02u:00 decision %d%% power %d W soc %d%%\n", h, (int)(action * 100.0f),
               (int)(power * 1000.0f), (int)(soc * 100.0f + 0.5f));
    }
    report("neural network, slowest of 24", slowest_decide);
    report("safety filter, slowest of 24", slowest_filter);
    timer_start();
    hb_learn(&home, 0, 0.6f);
    report("learning from one hour", timer_stop());
    printf("state: %u bytes, stack never used: %u bytes\n", (unsigned)sizeof home, untouched());
    printf("done\n");
    while (!(UCSR0A & _BV(TXC0))) {}
    cli();
    sleep_enable();
    sleep_cpu();                              /* ends the simulation */
    return 0;
}
