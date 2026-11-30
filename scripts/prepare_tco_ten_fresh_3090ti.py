"""Prepare the separate RTX 3090 Ti recovery transfer without renting compute."""

from prepare_tco_ten_fresh_3090 import POLICY_TI, PRIVATE_TI, DEVICE_TI, main


if __name__ == "__main__":
    main(POLICY_TI, PRIVATE_TI, DEVICE_TI)
