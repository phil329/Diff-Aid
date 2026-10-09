#!/usr/bin/env python
"""Public FLUX block-wise training entrypoint.

This wrapper keeps the public API small while preserving the historical
implementations under ``src.experiments``.
"""

import argparse
import importlib
import sys


ENTRYPOINTS = {
    ("baseline", "per_block"): "src.experiments.train_flux_blockwise_baseline",
    ("aid", "per_block"): "src.experiments.train_flux_blockwise_aid",
    ("dpo", "per_block"): "src.experiments.train_flux_blockwise_dpo_gated_dropout",
    ("dpo_legacy", "per_block"): "src.experiments.train_flux_blockwise_dpo",
    ("dpo", "shared"): "src.experiments.train_flux_blockwise_shared_aid",
    ("simpo", "per_block"): "src.experiments.train_flux_blockwise_simpo",
}


def parse_dispatch_args(argv):
    parser = argparse.ArgumentParser(
        description="Dispatch FLUX block-wise training to a preserved experiment implementation."
    )
    parser.add_argument(
        "--objective",
        choices=["baseline", "aid", "dpo", "dpo_legacy", "simpo"],
        default="dpo",
        help="Training objective/experiment family to run.",
    )
    parser.add_argument(
        "--modulator_sharing",
        choices=["per_block", "shared"],
        default="per_block",
        help="Use one modulator per transformer block or one shared modulator.",
    )
    return parser.parse_known_args(argv)


def main(argv=None):
    dispatch_args, remaining = parse_dispatch_args(sys.argv[1:] if argv is None else argv)
    key = (dispatch_args.objective, dispatch_args.modulator_sharing)
    if key not in ENTRYPOINTS:
        valid = ", ".join(f"{objective}/{sharing}" for objective, sharing in sorted(ENTRYPOINTS))
        raise SystemExit(f"Unsupported FLUX training combination {key}. Valid combinations: {valid}")

    module = importlib.import_module(ENTRYPOINTS[key])
    args = module.parse_args(remaining)
    return module.main(args)


if __name__ == "__main__":
    main()
