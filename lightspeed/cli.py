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
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 0

    W = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0], [2.0, 0.5, -1.0]])
    v = np.array([3.0, -5.0, 2.0])

    if args.backend == "ideal":
        backend = IdealBackend()
    else:
        backend = PhysicalSimulator(
            PhysicsConfig(bits=args.bits, noise_sigma=args.noise, seed=args.seed)
        )

    host = Host(backend)
    print(f"W @ v  (ideal):      {np.round(W @ v, 4)}")
    res = host.compute(W, v)
    print(f"W @ v  ({res.backend}): {np.round(res.value, 4)}  [{res.passes} optical passes]")
    print(f"relative error vs ideal: {host.relative_error(W, v):.4%}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
