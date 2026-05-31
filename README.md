# LightSpeed — Photonic Compute Accelerator (Software Foundation)

Simulates and orchestrates an optical matrix-vector multiplier. See the design spec at
`docs/superpowers/specs/2026-06-01-lightspeed-photonic-calculator-design.md`.

## Install
    pip install -e ".[dev]"

## Demo
    lightspeed --demo --bits 8 --noise 0.01 --seed 7

## Test
    pytest

## Layout
- `types.py` — MacRequest/MacResult + Backend protocol
- `ideal.py` — exact reference
- `signed.py` — sign handling: ± input split + balanced-detection weights (w = cos 2theta)
- `simulator.py` — physics-aware optical pipeline (fixed-range DAC inputs; weights auto-fit)
- `calibration.py` — nonlinearity pre-compensation
- `protocol.py` / `hardware.py` — FPGA control-loop codec + loopback transport
- `host.py` / `cli.py` — orchestration (input scaling) and demo

## Architecture note
The simulated device models a fixed-range DAC: input vectors are clipped to the DAC
full-scale (default ±1), and the `Host` is responsible for scaling arbitrary-magnitude
inputs into that range and rescaling the result. Weights auto-fit the modulator range.
