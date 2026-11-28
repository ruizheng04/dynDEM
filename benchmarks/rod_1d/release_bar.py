import argparse
import math
import time

from work.rod_review_R2_extension.nested_two import run_nested2


def main():
    parser = argparse.ArgumentParser(description="Released-bar benchmark")
    parser.add_argument("--target-ns", required=True, type=float)
    parser.add_argument("--wall-seconds", required=True, type=float)
    args = parser.parse_args()
    dt_ns = 0.125
    steps = args.target_ns / dt_ns
    if not math.isfinite(steps) or steps < 1 or not steps.is_integer():
        parser.error("--target-ns must be a positive multiple of 0.125 ns")
    if not math.isfinite(args.wall_seconds) or args.wall_seconds <= 120:
        parser.error("--wall-seconds must exceed the 120-second save reserve")
    result = run_nested2(
        "bar", dt_ns, args.target_ns,
        time.time() + args.wall_seconds, updates=2, explicit_stop=True,
    )
    print(result["status"], result["last_committed"])
    return 0 if result["status"] == "COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
