import argparse

from pricex.models import ensemble
from pricex.utils.paths import ROOT


def main():
    p = argparse.ArgumentParser(description="stack model scores into answer.csv")
    p.add_argument("--sources", nargs="+", default=None,
                   help="default: the submission set (ensemble.SUBMISSION_SOURCES); "
                        "auto: every tag with cands_<tag>_val.pkl and _test.pkl in outputs/")
    p.add_argument("--out", default=str(ROOT / "answer.csv"))
    a = p.parse_args()
    if a.sources == ["auto"]:
        sources = ensemble.discover()
    else:
        sources = a.sources or ensemble.SUBMISSION_SOURCES
    ensemble.run(sources, a.out)


if __name__ == "__main__":
    main()
