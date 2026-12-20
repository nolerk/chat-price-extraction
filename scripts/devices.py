import argparse

from pricex import runner
from pricex.utils import device


def main():
    p = argparse.ArgumentParser(description="show what torch and CatBoost see for the chosen --device")
    runner.add_device_arg(p)
    runner.configure_device(p.parse_args().device)
    device.report()


if __name__ == "__main__":
    main()
