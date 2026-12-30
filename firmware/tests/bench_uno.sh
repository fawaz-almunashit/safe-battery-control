#!/bin/sh
# Measures the firmware on a simulated Arduino Uno.
# Needs: apt-get install gcc-avr avr-libc simavr
set -e
cd "$(dirname "$0")"
build=$(mktemp -d)
avr-gcc -mmcu=atmega328p -DF_CPU=16000000UL -std=gnu99 -O2 -Wall -Wextra -Werror \
    -fshort-enums -ffunction-sections -Wl,--gc-sections bench_uno.c -o "$build/bench.elf" -lm
avr-size --mcu=atmega328p -C "$build/bench.elf" 2>/dev/null || avr-size "$build/bench.elf"
timeout 60 simavr -m atmega328p -f 16000000 "$build/bench.elf" 2>&1 | sed 's/\x1b\[[0-9;]*m//g; s/\.\.*$//' | grep -v '^Loaded\|^$'
rm -r "$build"
