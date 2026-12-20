import argparse

from pricex import runner


def main():
    p = argparse.ArgumentParser(description="train models on train and save them to models/<name>")
    runner.add_model_args(p)
    a = p.parse_args()
    runner.configure_device(a.device)
    for name in a.models:
        runner.train(name, a.models_dir, **runner.parse_overrides(a.set))


if __name__ == "__main__":
    main()
