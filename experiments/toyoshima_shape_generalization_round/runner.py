from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toyoshima-shape-generalization-round")
    parser.add_argument("card", choices=("transport",))
    args, rest = parser.parse_known_args(argv)
    if args.card == "transport":
        from experiments.toyoshima_shape_generalization_round.transport import transport
        return transport.main(rest)
    raise AssertionError(args.card)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
