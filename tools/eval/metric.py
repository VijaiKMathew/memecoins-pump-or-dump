"""PnL metric CLI + selftest."""

from __future__ import annotations

import argparse

from qaggle.metric import selftest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        if selftest():
            print("metric self-test passed")
            return 0
    else:
        if selftest():
            print("metric self-test passed")
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
