"""Prepare five exact Full10 model packets for a registered CUDA device."""

import argparse

from prepare_tco_ten_fresh_3090 import POLICY_CUDA, PRIVATE_CUDA, main, read


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=read(POLICY_CUDA)["gpu_profiles"], required=True)
    main(POLICY_CUDA, PRIVATE_CUDA, parser.parse_args().gpu)
