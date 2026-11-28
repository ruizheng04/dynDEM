import argparse
from pathlib import Path

from extensions.v9.common import PACKAGE
from extensions.v9.stage_hooks import timeline
from extensions.v9.stage_engine import run
from sent_runtime.config import load
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="SENT fracture benchmark")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--until-us", type=float, required=True)
    parser.add_argument("--wall-hours", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--method", choices=("dyndem", "direct"), default="dyndem")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load(PACKAGE / "case.json")
    if args.method == "direct":
        config["solver"]["route"] = "direct"
    indices = np.flatnonzero(np.isclose(timeline(config), args.until_us * 1e-6, rtol=0, atol=1e-14))
    if not len(indices) or indices[0] == 0:
        parser.error("The end time must be a positive time-grid node")
    if args.wall_hours <= 0 or args.threads < 1:
        parser.error("Wall hours and thread count must be positive")
    output = args.out.resolve()
    if output == PACKAGE or any(output.is_relative_to(PACKAGE / part) for part in ("code", "assets", "extensions")):
        parser.error("Choose a dedicated output directory")
    status = run(config, output, steps=int(indices[0]), device=args.device,
                 wall_hours=args.wall_hours, threads=args.threads, resume=args.resume,
                 continue_until=True)
    print(status["status"])
    return 0 if status["status"].startswith("COMPLETE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
