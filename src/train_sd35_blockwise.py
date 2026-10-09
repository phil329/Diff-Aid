#!/usr/bin/env python
"""Public SD3.5 block-wise training entrypoint."""

import argparse
import importlib
import sys


ENTRYPOINTS = {
    "dpo": "src.experiments.train_sd35_blockwise_dpo",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Dispatch SD3.5 block-wise training to a preserved experiment implementation."
    )
    parser.add_argument("--objective", choices=sorted(ENTRYPOINTS), default="dpo")
    dispatch_args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    module = importlib.import_module(ENTRYPOINTS[dispatch_args.objective])
    args = module.parse_args(remaining)
    return module.main(args)


if __name__ == "__main__":
    main()
