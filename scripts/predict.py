import argparse
from pathlib import Path

from pricex import runner


def main():
    p = argparse.ArgumentParser(description="score candidates on val and test into outputs/cands_<tag>_*.pkl and report the val metric")
    runner.add_model_args(p)
    p.add_argument("--out", type=Path, default=runner.OUT)
    a = p.parse_args()
    runner.configure_device(a.device)
    for name in a.models:
        runner.predict(name, a.models_dir, a.out, **runner.parse_overrides(a.set))


if __name__ == "__main__":
    main()
