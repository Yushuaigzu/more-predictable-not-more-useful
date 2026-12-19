"""Run on the project coordinator. No new calls if a data or power gate fails."""
import argparse
import time
import traceback
from .worker import OUT, load, save
from .phase_b import PILOT, TEST
from .queue import advance
from .report import render
from .score import score


def step(release=False):
    for split in (PILOT,TEST):
        folder = OUT/split
        if split==TEST and not release and not (folder/"lock.json").exists():
            return True
        if not (folder/"verified.json").exists():
            advance(split, submit=True)
        if not (folder/"verified.json").exists():
            return False
        output = folder/"score.json"
        if not output.exists():
            score(folder)
        if split==PILOT and not load(output)["proceed"]:
            print("Pilot stop rule applies. No test submissions.", flush=True)
            return True
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--release-on-pass", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args=parser.parse_args()
    while True:
        try:
            complete=step(args.release_on_pass)
        except Exception as exc:
            save(OUT/"review_b.json",dict(at=time.time(), error=str(exc), detail=traceback.format_exc()))
            render()
            raise
        render()
        if complete or not args.watch:
            break
        time.sleep(45)
