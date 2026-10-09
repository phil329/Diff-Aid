#!/usr/bin/env python
"""Public FLUX reward-training entrypoint."""

import argparse
import importlib
import sys


ENTRYPOINTS = {
    "hpsv2": "src.experiments.train_flux_blockwise_hpsv2",
    "hpsv2_multistep": "src.experiments.train_flux_blockwise_hpsv2_multistep",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Dispatch FLUX reward training to a preserved experiment implementation."
    )
    parser.add_argument("--reward_mode", choices=sorted(ENTRYPOINTS), default="hpsv2")
    dispatch_args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    module = importlib.import_module(ENTRYPOINTS[dispatch_args.reward_mode])
    args = module.parse_args(remaining)
    return module.main(args)


if __name__ == "__main__":
    main()
