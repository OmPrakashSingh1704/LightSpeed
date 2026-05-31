# LightSpeed Software Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the software foundation for the LightSpeed photonic compute accelerator — a physics-aware optical-MAC simulator, signed-value handling, calibration, and an FPGA control-loop codec — all interchangeable behind one `Backend` interface and validated with zero optics.

**Architecture:** Everything computes `result = W @ v` behind a single `Backend` protocol. An `IdealBackend` gives exact ground truth. A `PhysicalSimulator` models the real optical pipeline (intensity encoding → Malus multiply → optical sum → detection) with quantization, noise, nonlinearity, and polarization-extinction effects, plus the spec's signed-value scheme (± input split + balanced detection). A `HardwareBackend` speaks a serial codec over a pluggable transport; a `LoopbackTransport` wraps the simulator so the entire FPGA control loop is exercised in software before any board exists.

**Tech Stack:** Python 3.11+, NumPy, pytest. Flat package `lightspeed/` installed editable.

---

## File Structure

```
pyproject.toml                # project + pytest config
lightspeed/
  __init__.py                 # version + public exports
  types.py                    # MacRequest, MacResult, Backend protocol
  ideal.py                    # IdealBackend (exact W@v ground truth)
  signed.py                   # ± input split + balanced-detection weight encoding
  simulator.py                # PhysicsConfig + PhysicalSimulator backend
  calibration.py              # input pre-compensation for nonlinearity + CalibratedBackend
  protocol.py                 # number<->code codec + serial frame (FPGA control loop)
  hardware.py                 # Transport protocol, LoopbackTransport, HardwareBackend
  host.py                     # Host orchestrator + error metric vs reference
  cli.py                      # command-line demo
tests/
  test_types.py
  test_ideal.py
  test_signed.py
  test_simulator.py
  test_calibration.py
  test_protocol.py
  test_hardware.py
  test_host.py
  test_cli.py
```

Each file has one responsibility. `signed.py` holds the math shared by simulator and (future) hardware so the sign scheme is defined once (DRY).

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `lightspeed/__init__.py`
- Create: `tests/test_smoke.py`

- [ ] **Step 1: Write the failing test**

`tests/test_smoke.py`:
```python
import lightspeed


def test_version_exposed():
    assert isinstance(lightspeed.__version__, str)
    assert lightspeed.__version__
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed'`

- [ ] **Step 3: Create the project files**

`pyproject.toml`:
```toml
[project]
name = "lightspeed"
version = "0.1.0"
description = "Photonic compute accelerator software foundation"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["lightspeed*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

`lightspeed/__init__.py`:
```python
__version__ = "0.1.0"
```

- [ ] **Step 4: Install editable and run the test**

Run: `pip install -e ".[dev]"` then `pytest tests/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml lightspeed/__init__.py tests/test_smoke.py
git commit -m "chore: scaffold lightspeed package with pytest"
```

---

## Task 2: Core types and Backend protocol

**Files:**
- Create: `lightspeed/types.py`
- Test: `tests/test_types.py`

- [ ] **Step 1: Write the failing test**

`tests/test_types.py`:
```python
import numpy as np
import pytest

from lightspeed.types import MacRequest, MacResult


def test_macrequest_accepts_valid_shapes():
    req = MacRequest(W=np.eye(3), v=np.array([1.0, 2.0, 3.0]))
    assert req.W.shape == (3, 3)
    assert req.v.shape == (3,)


def test_macrequest_rejects_dim_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        MacRequest(W=np.ones((2, 3)), v=np.ones(4))


def test_macrequest_rejects_non_2d_W():
    with pytest.raises(ValueError, match="W must be 2-D"):
        MacRequest(W=np.ones(3), v=np.ones(3))


def test_macresult_defaults_to_one_pass():
    res = MacResult(value=np.array([1.0]), backend="ideal")
    assert res.passes == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.types'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/types.py`:
```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class MacRequest:
    """A matrix-vector multiply request: result = W @ v."""

    W: np.ndarray  # shape (m, n)
    v: np.ndarray  # shape (n,)

    def __post_init__(self) -> None:
        if self.W.ndim != 2:
            raise ValueError("W must be 2-D")
        if self.v.ndim != 1:
            raise ValueError("v must be 1-D")
        if self.W.shape[1] != self.v.shape[0]:
            raise ValueError(
                f"shape mismatch: W{self.W.shape} @ v{self.v.shape}"
            )


@dataclass(frozen=True)
class MacResult:
    """Result of a MAC plus metadata about how it was produced."""

    value: np.ndarray  # shape (m,)
    backend: str
    passes: int = 1  # optical passes used (the ± split uses 2)


class Backend(Protocol):
    """Anything that can compute W @ v. Simulator and hardware are interchangeable."""

    name: str

    def mac(self, request: MacRequest) -> MacResult: ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_types.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/types.py tests/test_types.py
git commit -m "feat: add MacRequest/MacResult types and Backend protocol"
```

---

## Task 3: IdealBackend (ground truth)

**Files:**
- Create: `lightspeed/ideal.py`
- Test: `tests/test_ideal.py`

- [ ] **Step 1: Write the failing test**

`tests/test_ideal.py`:
```python
import numpy as np

from lightspeed.ideal import IdealBackend
from lightspeed.types import MacRequest


def test_ideal_computes_exact_matrix_vector():
    W = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    v = np.array([7.0, 8.0, 9.0])
    res = IdealBackend().mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v)
    assert res.backend == "ideal"


def test_ideal_handles_negative_values_exactly():
    W = np.array([[1.0, -2.0], [-3.0, 4.0]])
    v = np.array([3.0, -5.0])
    res = IdealBackend().mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ideal.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.ideal'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/ideal.py`:
```python
from __future__ import annotations

from .types import MacRequest, MacResult


class IdealBackend:
    """Exact W @ v in floating point — the correctness reference."""

    name = "ideal"

    def mac(self, request: MacRequest) -> MacResult:
        return MacResult(value=request.W @ request.v, backend=self.name)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ideal.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/ideal.py tests/test_ideal.py
git commit -m "feat: add IdealBackend exact reference"
```

---

## Task 4: Signed-value math (± split + balanced detection)

**Files:**
- Create: `lightspeed/signed.py`
- Test: `tests/test_signed.py`

This implements the spec's two sign carriers: the ± input split (§6) and balanced-detection weights `w = cos(2θ)` (§3, §6).

- [ ] **Step 1: Write the failing test**

`tests/test_signed.py`:
```python
import numpy as np

from lightspeed.signed import split_sign, weight_to_angle, balanced_split


def test_split_sign_reconstructs_vector():
    v = np.array([3.0, -5.0, 0.0, 2.0])
    v_pos, v_neg = split_sign(v)
    assert np.all(v_pos >= 0)
    assert np.all(v_neg >= 0)
    np.testing.assert_allclose(v_pos - v_neg, v)


def test_weight_to_angle_inverts_cos2theta():
    w = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    theta = weight_to_angle(w)
    np.testing.assert_allclose(np.cos(2 * theta), w, atol=1e-12)


def test_balanced_split_difference_equals_signed_product():
    # D+ - D- must equal v_channel * w
    v_channel = 0.7
    for w in (-1.0, -0.3, 0.0, 0.6, 1.0):
        d_plus, d_minus = balanced_split(v_channel, w)
        assert d_plus >= 0 and d_minus >= 0
        np.testing.assert_allclose(d_plus - d_minus, v_channel * w, atol=1e-12)


def test_weight_to_angle_clamps_out_of_range():
    theta = weight_to_angle(np.array([2.0, -2.0]))
    np.testing.assert_allclose(np.cos(2 * theta), np.array([1.0, -1.0]), atol=1e-12)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_signed.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.signed'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/signed.py`:
```python
from __future__ import annotations

import numpy as np


def split_sign(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose v = v_pos - v_neg with both parts non-negative (the ± input split)."""
    v_pos = np.clip(v, 0.0, None)
    v_neg = np.clip(-v, 0.0, None)
    return v_pos, v_neg


def weight_to_angle(w: np.ndarray) -> np.ndarray:
    """Map a normalized weight w in [-1, 1] to the LC rotation angle theta with w = cos(2theta)."""
    w = np.clip(w, -1.0, 1.0)
    return 0.5 * np.arccos(w)


def balanced_split(v_channel, w):
    """Per-channel balanced detection: returns (D+, D-) such that D+ - D- = v_channel * w.

    D+ = v * cos^2(theta), D- = v * sin^2(theta); cos^2 - sin^2 = cos(2theta) = w.
    """
    theta = weight_to_angle(np.asarray(w, dtype=float))
    d_plus = np.asarray(v_channel, dtype=float) * np.cos(theta) ** 2
    d_minus = np.asarray(v_channel, dtype=float) * np.sin(theta) ** 2
    return d_plus, d_minus
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_signed.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/signed.py tests/test_signed.py
git commit -m "feat: add signed-value math (pm split + balanced detection)"
```

---

## Task 5: PhysicsConfig + normalization helper

**Files:**
- Create: `lightspeed/simulator.py`
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing test**

`tests/test_simulator.py`:
```python
import numpy as np

from lightspeed.simulator import PhysicsConfig, normalize


def test_physics_config_defaults_are_ideal():
    cfg = PhysicsConfig()
    assert cfg.bits >= 16
    assert cfg.noise_sigma == 0.0
    assert cfg.gamma == 1.0
    assert cfg.dark_current == 0.0
    assert np.isinf(cfg.extinction_ratio)


def test_normalize_scales_into_unit_range_and_recovers():
    W = np.array([[2.0, -4.0], [6.0, -8.0]])
    v = np.array([3.0, -5.0])
    W_n, v_n, scale = normalize(W, v)
    assert np.max(np.abs(W_n)) <= 1.0 + 1e-12
    assert np.max(np.abs(v_n)) <= 1.0 + 1e-12
    # scale lets us recover the true product
    np.testing.assert_allclose((W_n @ v_n) * scale, W @ v)


def test_normalize_handles_all_zero_inputs():
    W_n, v_n, scale = normalize(np.zeros((2, 2)), np.zeros(2))
    assert np.all(W_n == 0)
    assert scale == 0.0 or np.isfinite(scale)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.simulator'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/simulator.py`:
```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhysicsConfig:
    """Knobs for the physics-aware optical model. Defaults give the ideal (lossless) case."""

    bits: int = 16          # detector ADC resolution
    noise_sigma: float = 0.0  # gaussian detector noise (normalized detector units)
    gamma: float = 1.0      # source/LC intensity nonlinearity exponent (1.0 = linear)
    dark_current: float = 0.0  # additive detector offset (normalized units)
    extinction_ratio: float = float("inf")  # polarizer quality; inf = perfect
    seed: int | None = None


def normalize(W: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale W and v into [-1, 1] so they can be encoded as bounded light levels.

    Returns (W_n, v_n, scale) where (W_n @ v_n) * scale == W @ v.
    """
    w_max = float(np.max(np.abs(W))) if W.size else 0.0
    v_max = float(np.max(np.abs(v))) if v.size else 0.0
    w_div = w_max if w_max > 0 else 1.0
    v_div = v_max if v_max > 0 else 1.0
    W_n = W / w_div
    v_n = v / v_div
    scale = w_div * v_div
    return W_n, v_n, scale
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simulator.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/simulator.py tests/test_simulator.py
git commit -m "feat: add PhysicsConfig and normalize helper"
```

---

## Task 6: PhysicalSimulator — ideal pipeline (no impairments)

**Files:**
- Modify: `lightspeed/simulator.py`
- Test: `tests/test_simulator.py`

Builds the optical pipeline so that with default (ideal) config it reduces exactly to `W @ v`.

- [ ] **Step 1: Write the failing test (append to file)**

Append to `tests/test_simulator.py`:
```python
from lightspeed.simulator import PhysicalSimulator
from lightspeed.types import MacRequest


def test_simulator_ideal_config_matches_exact_product():
    W = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    v = np.array([3.0, -5.0, 2.0])
    sim = PhysicalSimulator(PhysicsConfig())  # ideal defaults
    res = sim.mac(MacRequest(W=W, v=v))
    np.testing.assert_allclose(res.value, W @ v, atol=1e-9)
    assert res.backend == "simulator"
    assert res.passes == 2  # ± input split


def test_simulator_reports_two_passes():
    sim = PhysicalSimulator(PhysicsConfig())
    res = sim.mac(MacRequest(W=np.eye(2), v=np.array([1.0, 1.0])))
    assert res.passes == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -k simulator_ideal -v`
Expected: FAIL — `ImportError: cannot import name 'PhysicalSimulator'`

- [ ] **Step 3: Write minimal implementation (append to file)**

Append to `lightspeed/simulator.py`:
```python
from .signed import split_sign, weight_to_angle
from .types import MacRequest, MacResult


class PhysicalSimulator:
    """Models the optical MAC pipeline: encode -> Malus multiply -> optical sum -> detect.

    Negative inputs use the ± split (two passes); negative weights use balanced detection.
    With an ideal PhysicsConfig the pipeline reduces to exact W @ v.
    """

    name = "simulator"

    def __init__(self, config: PhysicsConfig | None = None) -> None:
        self.config = config or PhysicsConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def _detect(self, summed: np.ndarray, full_scale: float) -> np.ndarray:
        """Detector model. Ideal config returns the input unchanged (overridden in later tasks)."""
        return summed

    def _one_pass(self, W_n: np.ndarray, v_pos: np.ndarray) -> np.ndarray:
        """Compute (D+ - D-) per output row for a non-negative input vector."""
        theta = weight_to_angle(W_n)          # shape (m, n)
        cos2 = np.cos(theta) ** 2
        sin2 = np.sin(theta) ** 2
        d_plus = (cos2 * v_pos).sum(axis=1)   # optical sum onto the + detector
        d_minus = (sin2 * v_pos).sum(axis=1)  # optical sum onto the - detector
        n = W_n.shape[1]
        full_scale = float(n) if n else 1.0
        return self._detect(d_plus, full_scale) - self._detect(d_minus, full_scale)

    def mac(self, request: MacRequest) -> MacResult:
        W_n, v_n, scale = normalize(request.W, request.v)
        v_pos, v_neg = split_sign(v_n)
        out = self._one_pass(W_n, v_pos) - self._one_pass(W_n, v_neg)
        return MacResult(value=out * scale, backend=self.name, passes=2)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simulator.py -v`
Expected: PASS (all simulator tests)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/simulator.py tests/test_simulator.py
git commit -m "feat: add PhysicalSimulator ideal optical pipeline"
```

---

## Task 7: Add ADC quantization to the detector

**Files:**
- Modify: `lightspeed/simulator.py` (replace `_detect`)
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing test (append to file)**

Append to `tests/test_simulator.py`:
```python
def test_quantization_introduces_bounded_error():
    W = np.array([[1.0, 0.5], [0.25, 1.0]])
    v = np.array([1.0, 1.0])
    coarse = PhysicalSimulator(PhysicsConfig(bits=4))
    res = coarse.mac(MacRequest(W=W, v=v))
    exact = W @ v
    # 4-bit detector: error present but bounded (not exact, not wild)
    err = np.max(np.abs(res.value - exact))
    assert err > 0.0
    assert err < 0.5


def test_more_bits_means_less_error():
    W = np.array([[1.0, 0.5], [0.25, 1.0]])
    v = np.array([1.0, 1.0])
    req = MacRequest(W=W, v=v)
    exact = W @ v
    err4 = np.max(np.abs(PhysicalSimulator(PhysicsConfig(bits=4)).mac(req).value - exact))
    err10 = np.max(np.abs(PhysicalSimulator(PhysicsConfig(bits=10)).mac(req).value - exact))
    assert err10 < err4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -k quantization -v`
Expected: FAIL — error is ~0 because `_detect` is still identity

- [ ] **Step 3: Replace the `_detect` method**

In `lightspeed/simulator.py`, replace the existing `_detect` method body with:
```python
    def _detect(self, summed: np.ndarray, full_scale: float) -> np.ndarray:
        """Detector model: quantize the summed optical power to `bits` ADC levels."""
        cfg = self.config
        x = summed
        if cfg.bits < 16 and full_scale > 0:
            levels = (1 << cfg.bits) - 1
            x = np.round(x / full_scale * levels) / levels * full_scale
        return x
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simulator.py -v`
Expected: PASS (all simulator tests)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/simulator.py tests/test_simulator.py
git commit -m "feat: model ADC quantization in detector"
```

---

## Task 8: Add nonlinearity, dark current, extinction, and noise

**Files:**
- Modify: `lightspeed/simulator.py` (`_one_pass` and `_detect`)
- Test: `tests/test_simulator.py`

- [ ] **Step 1: Write the failing test (append to file)**

Append to `tests/test_simulator.py`:
```python
def test_noise_is_seeded_and_repeatable():
    W = np.array([[1.0, 0.5]])
    v = np.array([1.0, 1.0])
    req = MacRequest(W=W, v=v)
    a = PhysicalSimulator(PhysicsConfig(noise_sigma=0.02, seed=42)).mac(req).value
    b = PhysicalSimulator(PhysicsConfig(noise_sigma=0.02, seed=42)).mac(req).value
    np.testing.assert_allclose(a, b)  # same seed -> identical


def test_noise_changes_result_but_stays_near_truth():
    W = np.array([[1.0, 0.5], [0.5, 1.0]])
    v = np.array([1.0, 1.0])
    req = MacRequest(W=W, v=v)
    exact = W @ v
    noisy = PhysicalSimulator(PhysicsConfig(noise_sigma=0.01, seed=1)).mac(req).value
    assert not np.allclose(noisy, exact)
    assert np.max(np.abs(noisy - exact)) < 0.3


def test_nonlinearity_biases_result_away_from_exact():
    W = np.array([[1.0, 1.0]])
    v = np.array([0.5, 0.5])
    req = MacRequest(W=W, v=v)
    exact = W @ v
    nonlin = PhysicalSimulator(PhysicsConfig(gamma=2.0)).mac(req).value
    assert not np.allclose(nonlin, exact)  # gamma!=1 distorts


def test_extinction_reduces_signed_contrast():
    # A pure negative weight should read less-negative with poor extinction.
    W = np.array([[-1.0]])
    v = np.array([1.0])
    req = MacRequest(W=W, v=v)
    perfect = PhysicalSimulator(PhysicsConfig()).mac(req).value[0]
    leaky = PhysicalSimulator(PhysicsConfig(extinction_ratio=10.0)).mac(req).value[0]
    assert perfect < leaky <= 0.0  # leaky is closer to zero (less negative)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -k "noise or nonlinearity or extinction" -v`
Expected: FAIL — impairments not yet modeled

- [ ] **Step 3: Replace `_one_pass` and `_detect`**

In `lightspeed/simulator.py`, replace `_one_pass` with:
```python
    def _one_pass(self, W_n: np.ndarray, v_pos: np.ndarray) -> np.ndarray:
        """Compute (D+ - D-) per output row for a non-negative input vector."""
        cfg = self.config
        encoded = v_pos ** cfg.gamma  # source/LC intensity nonlinearity

        theta = weight_to_angle(W_n)
        cos2 = np.cos(theta) ** 2
        sin2 = np.sin(theta) ** 2

        if np.isfinite(cfg.extinction_ratio):
            er = cfg.extinction_ratio
            plus_coef = cos2 + sin2 / er   # imperfect polarizer leaks the orthogonal state
            minus_coef = sin2 + cos2 / er
        else:
            plus_coef, minus_coef = cos2, sin2

        d_plus = (plus_coef * encoded).sum(axis=1)
        d_minus = (minus_coef * encoded).sum(axis=1)
        n = W_n.shape[1]
        full_scale = float(n) if n else 1.0
        return self._detect(d_plus, full_scale) - self._detect(d_minus, full_scale)
```

Replace `_detect` with:
```python
    def _detect(self, summed: np.ndarray, full_scale: float) -> np.ndarray:
        """Detector model: dark current -> quantize -> additive gaussian noise."""
        cfg = self.config
        x = summed + cfg.dark_current
        if cfg.bits < 16 and full_scale > 0:
            levels = (1 << cfg.bits) - 1
            x = np.round(x / full_scale * levels) / levels * full_scale
        if cfg.noise_sigma > 0:
            x = x + self._rng.normal(0.0, cfg.noise_sigma, size=np.shape(x))
        return x
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simulator.py -v`
Expected: PASS (all simulator tests, including earlier ideal/quantization ones)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/simulator.py tests/test_simulator.py
git commit -m "feat: model nonlinearity, dark current, extinction, and noise"
```

---

## Task 9: Calibration — input pre-compensation for nonlinearity

**Files:**
- Create: `lightspeed/calibration.py`
- Test: `tests/test_calibration.py`

Sweeps a single channel through a backend, builds an inverse map so the host can pre-distort inputs and linearize a `gamma != 1` device. Wraps any backend as a `CalibratedBackend`.

- [ ] **Step 1: Write the failing test**

`tests/test_calibration.py`:
```python
import numpy as np

from lightspeed.calibration import build_input_precompensation, CalibratedBackend
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig
from lightspeed.types import MacRequest


def test_precompensation_is_monotonic_and_bounded():
    sim = PhysicalSimulator(PhysicsConfig(gamma=2.0))
    comp = build_input_precompensation(sim, points=33)
    xs = np.linspace(0, 1, 50)
    ys = comp(xs)
    assert np.all(ys >= -1e-9) and np.all(ys <= 1 + 1e-9)
    assert np.all(np.diff(comp(np.linspace(0, 1, 50))) >= -1e-9)  # non-decreasing


def test_calibrated_backend_beats_uncalibrated_on_nonlinear_device():
    sim = PhysicalSimulator(PhysicsConfig(gamma=2.0))
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    v = np.array([0.5, 0.5])
    req = MacRequest(W=W, v=v)
    exact = W @ v

    raw_err = np.max(np.abs(sim.mac(req).value - exact))
    cal = CalibratedBackend(sim, build_input_precompensation(sim, points=65))
    cal_err = np.max(np.abs(cal.mac(req).value - exact))

    assert cal_err < raw_err
    assert cal.name == "calibrated(simulator)"


def test_calibration_is_noop_for_linear_device():
    sim = PhysicalSimulator(PhysicsConfig())  # gamma == 1
    comp = build_input_precompensation(sim, points=17)
    xs = np.linspace(0, 1, 20)
    np.testing.assert_allclose(comp(xs), xs, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_calibration.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.calibration'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/calibration.py`:
```python
from __future__ import annotations

from typing import Callable

import numpy as np

from .types import Backend, MacRequest, MacResult


def _measure_response(backend: Backend, requested: np.ndarray) -> np.ndarray:
    """Send each requested level through a 1x1 identity weight, record measured output."""
    measured = np.empty_like(requested)
    for i, x in enumerate(requested):
        res = backend.mac(MacRequest(W=np.array([[1.0]]), v=np.array([float(x)])))
        measured[i] = res.value[0]
    return measured


def build_input_precompensation(
    backend: Backend, points: int = 33
) -> Callable[[np.ndarray], np.ndarray]:
    """Return pre(desired) -> input_to_send so that measured(input_to_send) ~= desired.

    Built by sweeping inputs, normalizing the measured curve to [0, 1], then inverting it.
    """
    requested = np.linspace(0.0, 1.0, points)
    measured = _measure_response(backend, requested)

    span = measured[-1] - measured[0]
    if abs(span) < 1e-12:
        normalized = requested.copy()
    else:
        normalized = (measured - measured[0]) / span
    normalized = np.clip(normalized, 0.0, 1.0)

    def pre(desired: np.ndarray) -> np.ndarray:
        desired = np.clip(np.asarray(desired, dtype=float), 0.0, 1.0)
        # invert: find the requested input whose normalized measurement equals `desired`
        return np.interp(desired, normalized, requested)

    return pre


class CalibratedBackend:
    """Wraps a backend, pre-distorting the input vector to linearize the device response."""

    def __init__(self, backend: Backend, precomp: Callable[[np.ndarray], np.ndarray]) -> None:
        self._backend = backend
        self._precomp = precomp
        self.name = f"calibrated({backend.name})"

    def mac(self, request: MacRequest) -> MacResult:
        v = request.v
        scale = float(np.max(np.abs(v))) if v.size else 0.0
        if scale > 0:
            sign = np.sign(v)
            corrected = sign * self._precomp(np.abs(v) / scale) * scale
        else:
            corrected = v
        inner = self._backend.mac(MacRequest(W=request.W, v=corrected))
        return MacResult(value=inner.value, backend=self.name, passes=inner.passes)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_calibration.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/calibration.py tests/test_calibration.py
git commit -m "feat: add nonlinearity calibration and CalibratedBackend"
```

---

## Task 10: Protocol codec (FPGA control-loop number<->code)

**Files:**
- Create: `lightspeed/protocol.py`
- Test: `tests/test_protocol.py`

The serial codec the FPGA control loop uses: floats <-> fixed-width integer codes, plus a frame that packs a whole request/response.

- [ ] **Step 1: Write the failing test**

`tests/test_protocol.py`:
```python
import numpy as np
import pytest

from lightspeed.protocol import encode_value, decode_code, pack_vector, unpack_vector


def test_encode_decode_roundtrip_within_quantization():
    bits, vmax = 12, 4.0
    for x in (-4.0, -1.5, 0.0, 0.7, 3.99):
        code = encode_value(x, bits=bits, vmax=vmax)
        back = decode_code(code, bits=bits, vmax=vmax)
        assert abs(back - x) <= vmax / (2 ** bits)


def test_encode_clamps_out_of_range():
    code_hi = encode_value(99.0, bits=8, vmax=1.0)
    code_lo = encode_value(-99.0, bits=8, vmax=1.0)
    assert decode_code(code_hi, bits=8, vmax=1.0) == pytest.approx(1.0, abs=1e-6)
    assert decode_code(code_lo, bits=8, vmax=1.0) == pytest.approx(-1.0, abs=1e-6)


def test_pack_unpack_vector_roundtrip():
    v = np.array([-2.0, 0.0, 1.25, 3.5])
    blob = pack_vector(v, bits=12, vmax=4.0)
    assert isinstance(blob, (bytes, bytearray))
    out = unpack_vector(blob, count=len(v), bits=12, vmax=4.0)
    np.testing.assert_allclose(out, v, atol=4.0 / (2 ** 12))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_protocol.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.protocol'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/protocol.py`:
```python
from __future__ import annotations

import struct

import numpy as np


def encode_value(x: float, bits: int, vmax: float) -> int:
    """Map a float in [-vmax, vmax] to an unsigned integer code of `bits` width (clamped)."""
    levels = (1 << bits) - 1
    x = max(-vmax, min(vmax, float(x)))
    norm = (x + vmax) / (2 * vmax)  # -> [0, 1]
    return int(round(norm * levels))


def decode_code(code: int, bits: int, vmax: float) -> float:
    """Inverse of encode_value."""
    levels = (1 << bits) - 1
    norm = code / levels  # [0, 1]
    return norm * (2 * vmax) - vmax


def pack_vector(v: np.ndarray, bits: int, vmax: float) -> bytes:
    """Serialize a vector as a sequence of little-endian uint32 codes (one per element)."""
    codes = [encode_value(float(x), bits=bits, vmax=vmax) for x in v]
    return struct.pack(f"<{len(codes)}I", *codes)


def unpack_vector(blob: bytes, count: int, bits: int, vmax: float) -> np.ndarray:
    """Deserialize `count` uint32 codes back into a float vector."""
    codes = struct.unpack(f"<{count}I", blob)
    return np.array([decode_code(c, bits=bits, vmax=vmax) for c in codes])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_protocol.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/protocol.py tests/test_protocol.py
git commit -m "feat: add serial protocol codec for FPGA control loop"
```

---

## Task 11: HardwareBackend over a pluggable transport (loopback)

**Files:**
- Create: `lightspeed/hardware.py`
- Test: `tests/test_hardware.py`

Defines the `Transport` interface (what a real FPGA serial link will implement) and a `LoopbackTransport` that wraps the simulator, so the full encode→send→compute→receive→decode control loop runs in software today.

- [ ] **Step 1: Write the failing test**

`tests/test_hardware.py`:
```python
import numpy as np

from lightspeed.hardware import HardwareBackend, LoopbackTransport
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig
from lightspeed.types import MacRequest


def test_hardware_backend_over_loopback_matches_simulator():
    sim = PhysicalSimulator(PhysicsConfig(bits=12))
    transport = LoopbackTransport(sim, bits=12, vmax=8.0)
    hw = HardwareBackend(transport, bits=12, vmax=8.0)

    W = np.array([[1.0, -2.0], [3.0, 1.0]])
    v = np.array([2.0, -1.0])
    req = MacRequest(W=W, v=v)

    hw_res = hw.mac(req)
    sim_res = sim.mac(req)
    np.testing.assert_allclose(hw_res.value, sim_res.value, atol=8.0 / (2 ** 12) * 4)
    assert hw_res.backend == "hardware"


def test_hardware_backend_roundtrips_negative_and_zero():
    sim = PhysicalSimulator(PhysicsConfig(bits=12))
    transport = LoopbackTransport(sim, bits=12, vmax=8.0)
    hw = HardwareBackend(transport, bits=12, vmax=8.0)
    res = hw.mac(MacRequest(W=np.array([[1.0, 1.0]]), v=np.array([-3.0, 0.0])))
    np.testing.assert_allclose(res.value, np.array([-3.0]), atol=0.05)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_hardware.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.hardware'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/hardware.py`:
```python
from __future__ import annotations

from typing import Protocol

import numpy as np

from .protocol import pack_vector, unpack_vector
from .types import Backend, MacRequest, MacResult


class Transport(Protocol):
    """A byte link to a compute device. A real FPGA serial driver implements this."""

    def exchange(self, payload: bytes, rows: int, cols: int) -> bytes:
        """Send an encoded request (flattened W then v) and return encoded result bytes."""
        ...


class LoopbackTransport:
    """In-software transport: decodes the request, runs a simulator, re-encodes the result.

    Stands in for the FPGA + optics so the whole control loop is testable without hardware.
    """

    def __init__(self, backend: Backend, bits: int, vmax: float) -> None:
        self._backend = backend
        self._bits = bits
        self._vmax = vmax

    def exchange(self, payload: bytes, rows: int, cols: int) -> bytes:
        flat = unpack_vector(payload, count=rows * cols + cols, bits=self._bits, vmax=self._vmax)
        W = flat[: rows * cols].reshape(rows, cols)
        v = flat[rows * cols:]
        result = self._backend.mac(MacRequest(W=W, v=v))
        # result can exceed vmax (it is a sum); encode against a result-scaled range
        return pack_vector(result.value, bits=self._bits, vmax=self._vmax * cols)


class HardwareBackend:
    """Backend that talks to a device through a Transport using the serial codec."""

    name = "hardware"

    def __init__(self, transport: Transport, bits: int, vmax: float) -> None:
        self._transport = transport
        self._bits = bits
        self._vmax = vmax

    def mac(self, request: MacRequest) -> MacResult:
        rows, cols = request.W.shape
        payload = pack_vector(
            np.concatenate([request.W.reshape(-1), request.v]),
            bits=self._bits,
            vmax=self._vmax,
        )
        reply = self._transport.exchange(payload, rows=rows, cols=cols)
        value = unpack_vector(reply, count=rows, bits=self._bits, vmax=self._vmax * cols)
        return MacResult(value=value, backend=self.name, passes=2)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_hardware.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/hardware.py tests/test_hardware.py
git commit -m "feat: add HardwareBackend with loopback transport"
```

---

## Task 12: Host orchestrator + error metric

**Files:**
- Create: `lightspeed/host.py`
- Test: `tests/test_host.py`

- [ ] **Step 1: Write the failing test**

`tests/test_host.py`:
```python
import numpy as np

from lightspeed.host import Host
from lightspeed.ideal import IdealBackend
from lightspeed.simulator import PhysicalSimulator, PhysicsConfig


def test_host_compute_returns_backend_result():
    host = Host(PhysicalSimulator(PhysicsConfig()))
    W = np.array([[1.0, -2.0], [3.0, 4.0]])
    v = np.array([2.0, 1.0])
    res = host.compute(W, v)
    np.testing.assert_allclose(res.value, W @ v, atol=1e-6)


def test_host_relative_error_is_zero_for_ideal_backend():
    host = Host(IdealBackend())
    W = np.array([[1.0, 2.0], [3.0, 4.0]])
    v = np.array([1.0, 1.0])
    assert host.relative_error(W, v) == 0.0


def test_host_relative_error_grows_with_noise():
    clean = Host(PhysicalSimulator(PhysicsConfig()))
    noisy = Host(PhysicalSimulator(PhysicsConfig(noise_sigma=0.05, seed=3)))
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    v = np.array([1.0, 1.0])
    assert noisy.relative_error(W, v) > clean.relative_error(W, v)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_host.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.host'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/host.py`:
```python
from __future__ import annotations

import numpy as np

from .ideal import IdealBackend
from .types import Backend, MacRequest, MacResult


class Host:
    """Front-end orchestrator: drives a backend and scores it against a reference."""

    def __init__(self, backend: Backend, reference: Backend | None = None) -> None:
        self._backend = backend
        self._reference = reference or IdealBackend()

    def compute(self, W: np.ndarray, v: np.ndarray) -> MacResult:
        return self._backend.mac(MacRequest(W=np.asarray(W, float), v=np.asarray(v, float)))

    def relative_error(self, W: np.ndarray, v: np.ndarray) -> float:
        req = MacRequest(W=np.asarray(W, float), v=np.asarray(v, float))
        got = self._backend.mac(req).value
        ref = self._reference.mac(req).value
        denom = np.linalg.norm(ref)
        if denom == 0:
            return float(np.linalg.norm(got - ref))
        return float(np.linalg.norm(got - ref) / denom)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_host.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add lightspeed/host.py tests/test_host.py
git commit -m "feat: add Host orchestrator with relative-error metric"
```

---

## Task 13: CLI demo

**Files:**
- Create: `lightspeed/cli.py`
- Modify: `pyproject.toml` (add console entry point)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test**

`tests/test_cli.py`:
```python
from lightspeed.cli import main


def test_cli_demo_runs_and_reports_error(capsys):
    exit_code = main(["--demo", "--noise", "0.01", "--seed", "7"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "ideal" in out.lower()
    assert "simulator" in out.lower()
    assert "relative error" in out.lower()


def test_cli_rejects_unknown_backend():
    exit_code = main(["--demo", "--backend", "nonsense"])
    assert exit_code == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'lightspeed.cli'`

- [ ] **Step 3: Write minimal implementation**

`lightspeed/cli.py`:
```python
from __future__ import annotations

import argparse

import numpy as np

from .host import Host
from .ideal import IdealBackend
from .simulator import PhysicalSimulator, PhysicsConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lightspeed", description="Photonic MAC demo")
    parser.add_argument("--demo", action="store_true", help="run the built-in demo")
    parser.add_argument("--backend", default="simulator", choices=["simulator", "ideal"])
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    W = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0], [2.0, 0.5, -1.0]])
    v = np.array([3.0, -5.0, 2.0])

    if args.backend == "ideal":
        backend = IdealBackend()
    else:
        backend = PhysicalSimulator(
            PhysicsConfig(bits=args.bits, noise_sigma=args.noise, seed=args.seed)
        )

    host = Host(backend)
    ideal_val = IdealBackend().mac.__self__.mac  # noqa: F841  (kept simple below)
    ideal = IdealBackend()
    print(f"W @ v  (ideal):     {np.round(ideal.mac_value(W, v), 4)}"
          if hasattr(ideal, "mac_value") else
          f"W @ v  (ideal):     {np.round(W @ v, 4)}")
    res = host.compute(W, v)
    print(f"W @ v  ({res.backend}): {np.round(res.value, 4)}  [{res.passes} optical passes]")
    print(f"relative error vs ideal: {host.relative_error(W, v):.4%}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
```

> Note: keep the ideal print simple — replace the conditional block above with the single clean line shown in Step 3b to avoid the placeholder cruft.

- [ ] **Step 3b: Simplify the ideal print line**

Replace the `ideal_val = ...` line and the `print(... if hasattr ...)` block with exactly:
```python
    ideal = IdealBackend()
    print(f"W @ v  (ideal):      {np.round(W @ v, 4)}")
```

- [ ] **Step 4: Add console entry point to `pyproject.toml`**

Add this section to `pyproject.toml`:
```toml
[project.scripts]
lightspeed = "lightspeed.cli:main"
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pip install -e ".[dev]"` then `pytest tests/test_cli.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add lightspeed/cli.py pyproject.toml tests/test_cli.py
git commit -m "feat: add CLI demo with ideal-vs-simulator comparison"
```

---

## Task 14: Public exports + README + full suite

**Files:**
- Modify: `lightspeed/__init__.py`
- Create: `README.md`
- Test: full suite

- [ ] **Step 1: Write the failing test (append to smoke test)**

Append to `tests/test_smoke.py`:
```python
def test_public_exports_available():
    from lightspeed import (
        Host,
        IdealBackend,
        PhysicalSimulator,
        PhysicsConfig,
        MacRequest,
        MacResult,
    )

    assert all(
        x is not None
        for x in (Host, IdealBackend, PhysicalSimulator, PhysicsConfig, MacRequest, MacResult)
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smoke.py::test_public_exports_available -v`
Expected: FAIL — `ImportError: cannot import name 'Host' from 'lightspeed'`

- [ ] **Step 3: Update `lightspeed/__init__.py`**

`lightspeed/__init__.py`:
```python
__version__ = "0.1.0"

from .host import Host
from .ideal import IdealBackend
from .simulator import PhysicalSimulator, PhysicsConfig
from .types import MacRequest, MacResult, Backend

__all__ = [
    "__version__",
    "Host",
    "IdealBackend",
    "PhysicalSimulator",
    "PhysicsConfig",
    "MacRequest",
    "MacResult",
    "Backend",
]
```

- [ ] **Step 4: Create `README.md`**

`README.md`:
```markdown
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
- `signed.py` — ± input split + balanced-detection weights (w = cos 2θ)
- `simulator.py` — physics-aware optical pipeline
- `calibration.py` — nonlinearity pre-compensation
- `protocol.py` / `hardware.py` — FPGA control-loop codec + loopback transport
- `host.py` / `cli.py` — orchestration and demo
```

- [ ] **Step 5: Run the full suite**

Run: `pytest -v`
Expected: PASS (all tests across all files)

- [ ] **Step 6: Commit**

```bash
git add lightspeed/__init__.py README.md tests/test_smoke.py
git commit -m "feat: public exports, README, and green full suite"
```

---

## Deferred to later plans (hardware-gated)

These require purchased optics/electronics and are **physical bring-up runbooks**, not TDD code. Each gets its own plan when hardware is in hand. The software above already implements and validates their digital halves (encoding, signed handling, calibration, control-loop codec) against the simulator.

- **`2026-XX-XX-milestone-a-optics-bringup.md`** — LED array + printed mask + photodiode; single-channel → calibrate → scale → validate dot product against `PhysicalSimulator`.
- **`2026-XX-XX-milestone-b-polarization-mac.md`** — polarized source + LCD weights + PBS + balanced photodiodes; signed matrix-vector multiply; swap `LoopbackTransport` for a real serial `Transport` to the FPGA.

---

## Self-Review

**1. Spec coverage:**
- §2 firehose/MAC principle → simulator pipeline (Tasks 6–8). ✓
- §3 three pillars: polarization-encoded multiply (`cos²θ` Malus) + PBS routing + balanced detection → `signed.py` + `_one_pass` (Tasks 4, 6, 8). ✓
- §4 three-layer architecture + simulator-mirrors-optics → `Backend` protocol, `Host`, `LoopbackTransport` (Tasks 2, 11, 12). ✓
- §6 negative inputs via ± split → `split_sign` + two-pass `mac` (Tasks 4, 6). ✓
- §7 simulator (ideal + physics-aware) → `IdealBackend`, `PhysicalSimulator` (Tasks 3, 5–8). ✓
- §8 calibration/error handling (quantization, noise, nonlinearity, dark, extinction) → Tasks 7–9. ✓
- FPGA control-loop scaffolding → `protocol.py` + `hardware.py` (Tasks 10–11). ✓
- Physical Milestone A/B bring-up → explicitly deferred to hardware-gated plans. ✓ (intentional scope split)

**2. Placeholder scan:** Task 13 originally contained throwaway cruft in the ideal-print line; Step 3b removes it explicitly. No `TBD`/`TODO`/"handle edge cases" remain. ✓

**3. Type consistency:** `MacRequest(W, v)`, `MacResult(value, backend, passes)`, `Backend.name`/`.mac`, `PhysicsConfig(bits, noise_sigma, gamma, dark_current, extinction_ratio, seed)`, `split_sign`/`weight_to_angle`/`balanced_split`, `encode_value`/`decode_code`/`pack_vector`/`unpack_vector`, `Transport.exchange`, `Host.compute`/`relative_error` — all referenced consistently across tasks. ✓

---

## Implementation Deviations (as-built, 2026-06-01)

The plan was executed via subagent-driven development; the following deviations were made and committed on branch `lightspeed-software-foundation`:

1. **Fixed-range DAC input model (architectural).** The simulator no longer normalizes inputs per-request by `max|v|` (that hid the gamma nonlinearity and broke calibration). Inputs are now fractions of a fixed `PhysicsConfig.input_full_scale` (default 1.0), clipped beyond it; weights still auto-fit the modulator range. The **Host** scales arbitrary-magnitude input vectors into the DAC range and rescales results. This replaced Task 5's `normalize()` (later removed as dead code) and changed Task 6 `mac()`, Task 9 `CalibratedBackend` (no internal renormalization), Task 11 (in-range test inputs), and Task 12 (Host does the scaling).
2. **Calibration (Task 9):** original plan was unimplementable (single-channel probe could not observe gamma under per-request normalization). Fixed by the DAC model above; `CalibratedBackend` pre-distorts input magnitudes directly.
3. **Protocol codec (Task 10):** plan used `levels = (1<<bits)-1`, which failed the 0.0 round-trip tolerance. Changed to `levels = 1<<bits` with boundary saturation to +/-vmax.
4. **CLI (Task 13):** `main()` now wraps `parse_args` in `try/except SystemExit` so an invalid `--backend` returns exit code 2 (argparse raises rather than returns).
5. **Final-review fixes:** `HardwareBackend.mac` rejects W/v exceeding the codec vmax (was silent clipping); removed the orphaned `normalize()` helper.

Deferred minors (follow-up): `PhysicsConfig` value validation, `Host` behavior when `input_full_scale < 1.0`, tighter quantization/noise test bounds.

Final state: 34 tests passing across 10 test files.
