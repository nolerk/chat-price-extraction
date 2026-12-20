import argparse
from pathlib import Path

from pricex.utils import data, metric, submit


def main():
    p = argparse.ArgumentParser(description="Stepik metric for a predictions file")
    p.add_argument("--pred", required=True)
    p.add_argument("--split", default="val")
    a = p.parse_args()
    metric.report(submit.read(a.pred), data.load(a.split), Path(a.pred).name)


if __name__ == "__main__":
    main()
