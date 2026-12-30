/* The only function of <math.h> that the firmware needs. The browser supplies it. */
float tanhf(float x) __attribute__((import_module("env"), import_name("tanhf")));
