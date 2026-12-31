"""Phase 4 (afternoon): wait for a still board, then list the changed squares.

Needs calibration.json (Phase 2) and reference.png (Phase 3, press e there).
Set up the starting position, run this, then play moves by hand.
Keys:  b = take the current board as the new baseline (after fixing a mistake)
       q = quit
Run from the repo root:  python3 phase4/phase4_live.py [camera index or URL]
"""
import os
import sys

import cv2

HERE = os.path.dirname(__file__)
for p in ("phase1", "phase2", "phase3"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
from board_reader import grid_to_text, make_reference, prep, read_grid, starting_grid
from board_warp import draw_grid, load_calibration, warp
from motion import StabilityDetector, changed_squares, describe_change, plausible
from phase1_capture import LatestFrame


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    loaded = load_calibration()
    if not loaded:
        sys.exit("No calibration.json here. Run phase2/phase2_calibrate.py first.")
    if not os.path.exists("reference.png"):
        sys.exit("No reference.png here. Run phase3/phase3_live.py, empty board, press e.")
    matrix = loaded[1]
    ref = make_reference(cv2.imread("reference.png"))

    stream = LatestFrame(int(arg) if arg.isdigit() else arg)
    if not stream.running:
        sys.exit("Could not open the video source")

    detector = StabilityDetector()
    baseline = None                 # last accepted stable grid
    status = "waiting..."
    warmup = 90                     # skip the first frames: the phone camera is still adjusting its exposure

    while True:
        frame = stream.read()
        if frame is None:
            cv2.waitKey(10)
            continue
        flat = warp(frame, matrix)

        if warmup > 0:
            warmup -= 1
            view = flat.copy()
            cv2.putText(view, "camera warming up...", (10, 790), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imshow("flat board", view)
            cv2.waitKey(1)
            continue

        if detector.update(prep(flat)):
            grid, _ = read_grid(flat, ref)
            if baseline is None:
                baseline = grid
                print("Baseline taken:")
                print(grid_to_text(grid))
                print("looks like the start position:", grid == starting_grid(), "\n")
                status = "baseline set"
            else:
                changes = changed_squares(baseline, grid)
                if not changes:
                    status = "still, no change"          # prints nothing
                elif plausible(changes):
                    print(describe_change(changes), changes)
                    baseline = grid
                    status = "changed: " + " ".join(s for s, _, _ in changes)
                else:
                    print("ignored:", describe_change(changes), f"({len(changes)} squares)")
                    status = "ignored (hand?)"
        elif detector.still == 0:
            status = "MOVING"

        view = flat.copy()
        draw_grid(view, labels=False)
        cv2.putText(view, status, (10, 790), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow("flat board", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            grid, _ = read_grid(flat, ref)
            baseline = grid
            print("New baseline set.\n")

    stream.release()
    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
