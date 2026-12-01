# Firmware-in-the-loop harness

The node's firmware (seven C source files and nine headers, see `MANIFEST.txt`) is compiled unmodified for a PC; only what lies
below it is replaced by models: the serial port and RS-485 bus, the I2C converter bus, the MQTT client and the clock (`hostrt.c`,
`stubs/`). `harness.c` feeds two paths with forged inputs and records what the firmware hands to the MQTT publish call:

* the Modbus path: a pH/ORP/temperature probe answers with a frame built by the harness (CRC recomputed with the firmware's own routine);
* the ADS1115 path: a forged cell voltage on the converter input.

Each case is 16 cycles, the first six clean; cases are control, replay, bias, stuck, ramp, scale, bias_out_of_range (and crc_not_fixed on the
Modbus path). `run.py` builds, runs twice (the outputs must be byte-identical), and writes `out/results.jsonl`, `out/summary.md`, `out/SHA256.txt`.
The MQTT topic in the harness is the neutral string `topic/node`.

## The sources are not part of this copy

Their headers carry third-party copyright notices, and the decision to release them is separate from this review copy. `MANIFEST.txt` gives the git
blob id (`git hash-object`) and name of every source file as used for the shipped outputs. `run.py` detects that `src_tag/` is absent, prints how to
obtain the files, and, when a copy is supplied (`--src DIR` or `fw/src_tag/`), refuses to build if any file differs from the manifest.

## Release variants (for the rights holders' decision)

A second variant of this bundle can include the sources with the copyright notices, the broker address and project identifiers redacted. That needs the
rights holders' permission first, and it changes the sources: every redacted file gets a new git blob id, so the manifest is regenerated and refers to the
redacted files, not to the ones that produced the shipped outputs (the outputs themselves stay the same, since only comments and strings outside the
tested path change).
