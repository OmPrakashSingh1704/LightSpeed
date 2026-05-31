# LightSpeed — Photonic Compute Accelerator (Design Spec)

- **Date:** 2026-06-01
- **Status:** Draft for review
- **Owner:** Independent build (solo + modest budget, no lab)
- **One-liner:** A tabletop optical computer that physically performs matrix/vector math with light, orchestrated by an FPGA — a hobbyist-scale, free-space proof of the same architecture commercial photonic processors (e.g. Lightmatter) industrialize on a chip.

---

## 1. Summary

We are building a **photonic compute accelerator**: light does the math, electronics do everything else. Numbers are encoded onto light, light performs **multiply-accumulate (MAC)** in a single pass, photodetectors read the result, and an **FPGA** handles encoding, decoding, precision, memory, decisions, and calibration.

The build proceeds in two milestones that share one architecture:

- **Milestone A** — a cheap, fixed-weight **intensity dot-product** demonstrator. Goal: "first light," prove that light computes. ~$100–400, ~1 week of optics bring-up.
- **Milestone B** — a **programmable polarization MAC** with electronically reconfigurable weights, conditional routing, and signed arithmetic. This is the real deliverable. ~$500–2,500.

A **software simulator** mirrors the optical core's exact numeric interface and is built first, so the entire electronics + host stack can be developed and tested before any optics arrive, and every real measurement can be checked against it.

---

## 2. Motivation & Key Insight

Photons are extraordinary at *one* job and poor at most others. The design is built entirely around respecting that.

**Why light is fast at MAC:**
- **Multiply = attenuation.** Light of brightness `a` through a filter passing fraction `b` emerges at `a × b`. The multiply happens instantly, just by passing through the medium.
- **Add = beam combination.** Several beams landing on one detector deliver summed power; the detector reads `Σ`. Addition is free.
- **Parallelism = no interaction.** Beams pass through each other without interfering, so thousands of multiply-adds happen simultaneously, in the time light crosses the device.

**Why light is bad at being a "calculator":**
- **Analog & low-precision** (~4–6 bits reliably) — wrong for exact scalar arithmetic like `7×8=56`.
- **No parallelism payoff for single ops** — the conversion overhead (DAC in, ADC out) dwarfs one multiply.
- **No native logic, memory, or control flow** — photons ignore each other (logic needs weak, expensive nonlinearity) and never stop moving (no native memory).

> **Design mantra: light is a firehose, not a scalpel.** Blast a massive batch of multiply-adds through it in parallel; hand every precise/sequential/decision task to the FPGA.

This is also exactly how commercial photonic processors work — they accelerate AI matrix multiplication in light and do activations, memory, and control in electronics. They tame the free-space stability problem through **chip integration** (silicon-photonic waveguides + on-chip interferometers) and use **optical fiber** mainly for high-bandwidth data movement between chips. Integration is what a solo builder cannot do — so we demonstrate the same physics free-space and small.

---

## 3. The Three Pillars

These were derived collaboratively and anchor Milestone B's optical core:

1. **Polarization encoding.** Values ride on the polarization state of light; a polarization rotator multiplies via **Malus's law** (`I = I₀·cos²θ`). A liquid-crystal cell rotates polarization by a voltage the FPGA sets → an electronically programmable multiply.
2. **PBS routing = "if".** A **polarizing beam splitter** sends horizontally-polarized light to one port and vertically-polarized light to another — a physical conditional. The *decision* is set electronically (the FPGA rotates the polarization); the *branch* executes at light speed.
3. **Balanced detection = signed math.** Optical power is never negative. To represent signed weights, positive contributions go to one polarization/port and negative to the orthogonal one; a PBS separates them to two detectors `D⁺` and `D⁻`, and `D⁺ − D⁻` yields the signed result. (A polarizer *cannot* "undo" Malus's law — projection is lossy and irreversible — but a PBS can separate signs, which is the operation actually needed.)

Cross-cutting constant: **the FPGA is the brain.** All `if`, memory, precision, sign handling, calibration, and I/O live in electronics.

---

## 4. Architecture

Three layers. The shape is constant across A → B; only the optical core is upgraded.

```
HOST (PC, Python)         type matrix+vector / pick demo · send & plot · run SIMULATOR
        │  USB / serial (numbers)
FPGA (electronics)        DACs: numbers→drive voltages · ADCs: detector→numbers
        │                 control loop · timing · calibration · sign handling · ALL if/memory/precision
        │  analog drive ↓ / sense ↑
OPTICAL CORE (photons)    A: LEDs → printed mask → photodiode
                          B: polarized light → LCD weights → PBS → balanced photodiodes  (Pillars 1·2·3)
                          encode → multiply(Malus) → sum(beams merge) → detect — one pass, light speed
```

**Two decisions baked in:**
- **The simulator mirrors the optical core's exact `(numbers in) → (numbers out)` interface.** Build/test the full stack before optics; A/B every real measurement against it to localize alignment/calibration bugs.
- **A → B is a swap, not a rebuild.** Host + most FPGA logic are reused; the optical core is physically replaced and sign/polarization handling is added.

---

## 5. Milestone A — Fixed-Mask Intensity Dot Product

**Goal:** compute `v · w` physically with light (worked example `[3,5,2]·[4,1,6] = 29`). First light, cheapest path.

### Optical core
- **Input vector `v`:** one LED per element; brightness ∝ `vᵢ`, set by the FPGA.
- **Weights `w`:** a **printed grayscale transparency**; each cell's transmission ∝ `wᵢ`. Light leaving cell *i* = `vᵢ·wᵢ`.
- **Sum:** a lens/diffuser focuses all beams onto **one photodiode** → photocurrent ∝ `Σ vᵢwᵢ`.
- **Scale path:** 2D mask + a row of photodiodes → full matrix-vector multiply (same physics).

### Electronics
- Low-cost FPGA board (e.g. Tang Nano 9K ~$15, or Arty).
- **Drive:** FPGA PWM → RC filter → LED driver per channel (or a small SPI DAC).
- **Sense:** photodiode → transimpedance amplifier (TIA) → SPI ADC (e.g. ADS1115) → FPGA.
- **Calibrate:** FPGA sweeps known inputs and builds a per-channel correction table.

### Key decisions
- **Weights are fixed in the printed mask; the input vector `v` is swept.** Changing weights means reprinting a mask (acceptable for a proof; B fixes this).
- **Single LED color** so mask attenuation is consistent across channels.
- **Positive numbers only** (signs deferred to B).
- Target precision **~3–5 bits** (encode small integers / normalized values).

### Honest limits
~3–5 bit precision · weights frozen in print · positive-only · requires calibration for LED nonlinearity and temperature drift.

---

## 6. Milestone B — Programmable Polarization MAC

**Goal:** an electronically reconfigurable, signed matrix-vector multiplier — the real deliverable, exercising all three pillars.

### Optical core
- **Source:** a polarized laser diode (or LED + polarizer), collimated/expanded to illuminate a panel.
- **Input vector `v`:** per-channel source intensity ∝ `vᵢ`, set by the FPGA (as in A). Intensity is non-negative, so **negative inputs are handled electronically by a ± split:** decompose `v = v⁺ − v⁻` (both non-negative), run the optical pass twice, and subtract the two results in the FPGA. This keeps precision (vs. a bias offset) at the cost of 2× passes. Combined with signed weights below, the system handles a fully signed matrix × fully signed vector.
- **Programmable weights via LCD (Pillar 1):** each weight is a liquid-crystal cell that rotates polarization by angle `θ` set by an FPGA voltage. Budget path: a **salvaged small TFT/LCD panel** (strip backlight/polarizers, drive the bare LC layer); premium path: a spatial light modulator (SLM).
- **Signed weight via PBS + balanced detection (Pillars 2 & 3):** a rotation feeds a PBS so the split between ports encodes sign — `D⁺ − D⁻ ∝ cos²θ − sin²θ = cos(2θ)`. `θ = 45°` → zero weight; `θ < 45°` → positive; `θ > 45°` → negative.
- **Sum:** all channels' `D⁺` beams onto one photodiode, all `D⁻` onto another; the balanced pair outputs `Σ vᵢ·wᵢ(signed)`.
- **Matrix:** rows of the LCD = matrix rows; one detector pair per output element.

### Electronics
- Reuses A's FPGA, drive, sense, and calibration foundation.
- Adds: **LCD/SLM weight-write path** (the hardest new sub-problem — raw panel driving is fiddly; a small array of discrete variable retarders is a fallback for low channel counts), **balanced photodiode pairs**, and **sign arithmetic** in the FPGA.

### Data flow (one calculation)
Host sends matrix `W` + vector `v` → FPGA writes `W` into the LCD as per-cell angles and sets source intensities ∝ `v` → light: **polarize → rotate (weight) → PBS (split signs) → sum on detector pairs** → FPGA reads each `(D⁺, D⁻)`, computes `D⁺−D⁻`, applies calibration → returns output vector → host compares against the simulator.

### Honest limits
Harder alignment · LCD reconfiguration is slow (~ms refresh) · ~4–6 bit precision · salvaged-LCD quirks · polarization extinction ratio caps accuracy.

---

## 7. The Simulator (cross-cutting, built first)

A Python module exposing the **same interface** as the optical core: `mac(W, v) → result_vector`. Two layers:

- **Ideal model:** exact `W·v` (ground truth for correctness).
- **Physics-aware model:** injects realistic effects — quantization to N bits, shot/ADC noise, LED/LC nonlinearity, polarization extinction limits, dark current — so software can rehearse calibration and tolerance checks before hardware exists.

The host can target *simulator* or *hardware* interchangeably; regression tests run against the simulator in CI-style fashion.

> **As-built note (fixed-range DAC):** the simulated device treats inputs as fractions of a **fixed** DAC full-scale (clipped beyond it) rather than renormalizing per request — this is what makes the nonlinearity observable and calibration meaningful. Weights auto-fit the modulator's ±1 range. The **Host** owns scaling arbitrary-magnitude inputs into the DAC range and rescaling results. See the implementation-deviations record in the plan doc.

---

## 8. Error Handling & Calibration

| Concern | Mitigation |
|---|---|
| Ambient / stray light | Light-tight enclosure; subtract a per-cycle dark reading; baffles between channels |
| LED / LC nonlinearity & thermal drift | FPGA calibration sweep → per-channel correction table; reference channel |
| ADC / shot noise | Average N samples per measurement |
| Channel crosstalk | Baffles, or sequential per-channel measurement |
| Mask / LCD transmission ≠ intended weight | Characterize each cell; store measured transfer curve and invert in FPGA |
| Polarization extinction (B) | Calibrate the `θ → signed-weight` curve empirically; clamp to usable range |
| Sign-rail imbalance (B) | Periodic zero-weight (`θ=45°`) calibration of the `D⁺/D⁻` baseline |
| Negative inputs (B) | `± split`: run `v⁺` and `v⁻` passes, subtract in FPGA. Calibrate both passes identically so the subtraction cancels common-mode error |

**Why signs need physical carriers at all.** In a digital computer the sign is free because a number is a *symbol* and "negative" is a convention (e.g. two's complement) layered on always-positive voltages. In the optical core the value *is* a physical magnitude (light power ≥ 0), so there is nothing to reinterpret — a sign requires a real physical "opposite": a second detector whose reading is subtracted (balanced detection, for weights), a second pass (± split, for inputs), or a 180° phase flip in coherent encoding (see §14, Milestone C).

---

## 9. Testing Strategy

**Bring-up order (A):**
1. Build the simulator; validate host ↔ FPGA ↔ simulator loop with no optics.
2. Single channel: one LED + one mask cell → verify `vᵢ·wᵢ` is monotonic.
3. Calibrate the channel.
4. Add channels one at a time; verify partial sums.
5. Full dot product vs simulator within ±1 LSB at target bit depth.

**Bring-up order (B):**
1. Single LC cell: verify `θ → cos²θ` transmission and `θ → cos(2θ)` signed output via the PBS pair.
2. Calibrate one signed channel end-to-end.
3. Scale to N channels (vector), then to rows (matrix).
4. Full signed matrix-vector multiply vs simulator within tolerance.

**Acceptance:** for a fixed set of test matrices/vectors, hardware output matches the simulator's quantized prediction within the stated bit tolerance, repeatably across power cycles after calibration.

---

## 10. Bill of Materials (indicative)

| Item | Milestone | Rough cost |
|---|---|---|
| FPGA dev board (Tang Nano 9K / Arty) | A, B | $15–150 |
| LEDs / laser diodes (per channel) | A, B | $1–50 ea |
| Printed grayscale transparency mask | A | <$20 |
| Photodiodes + TIA op-amps | A, B | $1–20 ea |
| SPI ADC (e.g. ADS1115) | A, B | $5–15 |
| Lenses / diffuser / mounts / breadboard | A, B | $50–300 |
| Light-tight enclosure | A, B | $20–80 |
| Polarizers + PBS cube(s) | B | $30–200 |
| LCD panel (salvaged) or SLM | B | $0–2,000 |
| **Milestone A total** | | **~$100–400** |
| **Milestone B total** | | **~$500–2,500** |

---

## 11. Roadmap / Sequencing

1. **Simulator + host + FPGA loop** (no optics) — software-complete, fully testable.
2. **Milestone A optics bring-up** — single channel → calibrate → scale → validate dot product.
3. **A → B swap** — replace optical core, add polarization/sign handling, reuse host + FPGA core.
4. **Milestone B validation** — signed matrix-vector multiply vs simulator.
5. **Showcase** — measure and present the optical step's speed and a real workload (e.g. a tiny neural-network layer's MAC).

---

## 12. Scope & Non-Goals (YAGNI)

**In scope:** free-space optical MAC (dot product → matrix-vector), FPGA control plane, host UI, physics-aware simulator, calibration.

**Out of scope / explicit non-goals:**
- A general-purpose calculator or CPU (light is wrong for scalar/sequential/exact math).
- Fabricating an integrated photonic chip (needs a foundry, EDA tools, $100M-scale resources).
- Coherent Mach-Zehnder interferometer meshes on a free-space bench (Milestone "C") — recorded as a future dream; impractical solo due to stability/alignment, and only sensible once integrated.
- High-precision / exact arithmetic — this is an analog accelerator, ~4–6 bits.
- All-optical logic, memory, or control flow.

---

## 13. Honest Definition of Success

This build will **not** be the world's fastest calculator — it will be slow and low-precision. Success is:
- A working tabletop machine that **physically computes matrix math with light**, verifiable against the simulator.
- A genuine demonstration of the **same architecture** commercial photonic processors use (encode → optical MAC → detect → electronic everything-else), at hobbyist scale.
- A measured, presentable result showing the optical MAC step itself executing in a single light-speed pass, plus the deep understanding gained building it.

---

## 14. Future Work

- **Milestone C:** coherent interferometric core (the commercial method) — only viable with integration / lab access. **Signs in C are carried by phase, not by balanced detection:** encode values as field amplitude, represent a negative with a **180° (π) phase flip**, and let interference subtract natively (`E₁ + (−|E₂|)`), reading the sign via homodyne/coherent detection. This is more elegant and is exactly how commercial chips do it, but it requires a coherent laser and **sub-wavelength (~nm) phase stability** — a half-wavelength (~250–300 nm) path drift flips a sign — hence the optical-table/thermal-control/active-stabilization demands that make it impractical free-space and the reason B uses bench-robust balanced detection instead.
- **Wavelength multiplexing:** multiple colors for added parallelism.
- **Integration:** a foundry shuttle PIC, if institutional access ever appears.
- **Workload demos:** run a small neural-network inference layer entirely through the optical MAC.

---

## 15. Open Questions

- LCD weight-write path for Milestone B: salvaged TFT panel vs discrete variable retarders vs SLM — resolve based on channel count and budget at the time.
- Channel count target for the first matrix demo (e.g. 3×3 vs 8×8) — drives optics complexity and BOM.
- Exact FPGA board choice — pin/IO count and ADC/DAC peripheral availability.
