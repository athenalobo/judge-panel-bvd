import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jpbvd.config import load_config  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/default.yaml"))
    return p


def cfg_from(args):
    return load_config(args.config)
