#!/usr/bin/env python
"""Public FLUX LoRA training entrypoint."""

import argparse
import importlib
import sys


ENTRYPOINTS = {
    "sft": "src.experiments.train_flux_lora_sft",
    "dpo": "src.experiments.train_flux_lora_dpo",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Dispatch FLUX LoRA training to a preserved experiment implementation."
    )
    parser.add_argument("--objective", choices=sorted(ENTRYPOINTS), default="dpo")
    dispatch_args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    module = importlib.import_module(ENTRYPOINTS[dispatch_args.objective])
    args = module.parse_args(remaining)
    return module.main(args)


if __name__ == "__main__":
    main()
