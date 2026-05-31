# LightSpeed — Bill of Materials (India sourcing)

> Prices are approximate (mid-2026) and fluctuate; confirm stock/delivery at checkout. Quantities assume a **3-channel** first demo (the `[3,5,2]·[4,1,6]` example). Scale LED/detector counts with channel count.

## Software foundation — ₹0
PC + Python 3.11 + NumPy + pytest. No purchase. Build & test the whole stack before buying optics.

---

## Milestone A — fixed-mask intensity dot product (~₹3,000–4,500)

| # | Item | Qty | Approx ₹ | Source |
|---|------|-----|----------|--------|
| 1 | Sipeed Tang Nano 9K FPGA board | 1 | 1,900 | Robu / Probots / Amazon.in |
| 2 | MCP4728 quad 12-bit I²C DAC (drives LED brightness) | 1 | 400–700 | Robocraze / Amazon.in / Evelta |
| 3 | ADS1115 16-bit I²C ADC (reads photodiode) | 1 | 150–300 | Robu / Robokits / Hubtronics |
| 4 | BPW34 PIN photodiode (the detector) | 1–2 | 50–80 ea | Robu / DNA Tech / Graylogix |
| 5 | LM358 op-amp (transimpedance amp) | 2–5 | 6–20 ea | Robu / Robocraze |
| 6 | Red 5mm LEDs, same batch/colour (input channels) | 10 | ~60/pack | local / Robu |
| 7 | Biconvex lens (focuses beams onto photodiode) | 1 | 75–250 | Amazon.in / IndiaMART (Fine Optical, Roorkee) |
| 8 | Breadboard + jumper wires | 1 | 150–300 | Robu / Robocraze |
| 9 | Resistor assortment kit | 1 | 100–200 | Robu |
| 10 | Black project box / enclosure (light-tight) | 1 | 100–300 | Robu / local |
| — | **Printed grayscale mask** = inkjet/laser print on **OHP transparency film** | — | <50 | local print shop |

Notes:
- The MCP4728 gives 4 analog channels — enough for a 3-input demo. PWM+RC off the FPGA is a free fallback.
- Mask: print the weight pattern as grayscale on OHP film; characterize actual transmission and correct in the FPGA (the `calibration.py` step).

---

## Milestone B — programmable polarization MAC (add ~₹2,500–6,000 on top of A)

| # | Item | Qty | Approx ₹ | Source |
|---|------|-----|----------|--------|
| 11 | 650nm red laser diode module (polarized, coherent-ish source) | 1–3 | 60–150 ea | Robu / Robocraze / Roboway |
| 12 | Linear polarizer film sheets (encode/analyze polarization) | 1 set | 400–900 | Amazon.in / Holmarc (Kochi) |
| 13 | **Polarizing beam splitter cube, 10mm, 650nm** (sign routing) | 1–3 | 500–1,500 ea | ⚠ import (Amazon.com) **or** Holmarc custom quote |
| 14 | Extra BPW34 photodiodes (balanced detection = pairs) | +4–6 | 50–80 ea | Robu / DNA Tech |
| 15 | Extra LM358 + 2nd ADS1115 (more detector channels) | +1 ea | ~300 | Robu |
| 16 | LCD weight panel — **salvaged** small TFT/transmissive LCD, or an SLM (premium) | 1 | 0 (salvage) – 30,000+ (SLM) | salvage / specialist |

⚠ **Sourcing caveats:**
- **PBS cube (#13)** is the hard-to-get item locally. Amazon.in rarely stocks it; Amazon.com lists 650nm 10mm PBS cubes that ship to India (slower/customs), or get a quote from **Holmarc** (Indian optics maker — note their *standard* catalog cubes are metallic non-polarizing, so ask specifically for a *polarizing* cube).
- **LCD weight path (#16)** is the genuinely fiddly research bit (per the spec's open question). Start by salvaging a small LCD; an SLM is the clean-but-expensive route. Resolve this only after Milestone A works.

---

## Sources
- [Tang Nano 9K — Robu.in](https://robu.in/product/sipeed-tang-nano-9k-core-board-based-on-gowin/) · [Probots](https://probots.co.in/sipeed-tang-nano-9k-fpga-development-board.html) · [Amazon.in](https://www.amazon.in/Sipeed-Development-Board-GW1NR-9-RISC-V/dp/B0BCXYWV3T)
- [ADS1115 ADC — Robu.in](https://robu.in/product/i2c-ads1115-16-bit-adc-4-channel-module-with-programmable-gain-amplifier/) · [Robokits](https://robokits.co.in/development-board/accessories-for-boards/ads1115-16-bit-i2c-adc-analog-to-digital-converter-module) · [Hubtronics](https://hubtronics.in/1716)
- [MCP4728 DAC — Robocraze (7Semi)](https://robocraze.com/products/7semi-mcp4728-quad-dac-module) · [Amazon.in](https://www.amazon.in/MCP4728-Module-Digital-Analog-Converter/dp/B0DJKRN1JF) · [Evelta (Adafruit)](https://evelta.com/adafruit-mcp4728-quad-dac-with-eeprom/)
- [BPW34 photodiode — Robu.in](https://robu.in/product/bpw34-vishay-bpw34-photodiode-65-2-na-900-nm-dip-2/) · [DNA Technology](https://www.dnatechindia.com/bpw-34-pin-photodiode.html) · [Graylogix](https://www.graylogix.in/product/bpw34-pin-photodiode-sensor) · [element14 India](https://in.element14.com/vishay/bpw34/photodiode-2na-900nm-rectangular/dp/1045425)
- [LM358 op-amp — Robu.in](https://robu.in/product/lm358p-pdip-8-high-gain-operational-amplifier-pack-of-5-ics/) · [Robocraze](https://robocraze.com/products/lm358)
- [650nm laser module — Robu.in](https://robu.in/product/650nm-6mm-5v-dc-5mw-mini-laser-dot-diode-module/) · [Robocraze](https://robocraze.com/products/650nm-6mm-5v-dc-mini-laser-dot-diode-module)
- [Biconvex lens — Amazon.in search](https://www.amazon.in/biconvex-lens/s?k=biconvex+lens) · [Fine Optical (IndiaMART)](https://dir.indiamart.com/impcat/double-convex-lens.html)
- [Linear polarizer film — Amazon.in](https://www.amazon.in/Polarized-Polarizing-Non-Adhesive-Educational-Photography/dp/B08XWDJ4GM) · [Holmarc film polarizers](https://www.holmarc.com/linear_film_polarizer.php)
- [PBS cube (import) — Amazon.com 10mm 650nm](https://www.amazon.com/650nm-Transparent-Polarizing-Splitter-Laser/dp/B0969Z83TV) · [Holmarc beamsplitters](https://www.holmarc.com/beamsplitters.php)
