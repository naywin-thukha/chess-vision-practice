"""Phase 6: record a real game on video so it can be replayed offline.

    python3 phase6/record_game.py game1 [camera index or URL]

Makes recordings/game1/ with video.avi, a copy of calibration.json and reference.png
(so the recording is self-contained), and an empty moves.txt.
Play a whole game by hand (both sides), moving pieces the way you normally do.
Press q to stop. AFTERWARDS write the moves that were really played into moves.txt,
one line or many, both sides in order, UCI (e2e4) or SAN (Nf3): that is the answer
key the replay is scored against.

The window warns "CAMERA MOVED" if the board shifts out of the saved calibration,
so you do not waste a recording.
Run from the repo root, where calibration.json and reference.png are.
"""
import argparse
import os
import shutil
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("phase1", "phase2", "phase3"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from board_reader import prep
from board_warp import load_calibration, warp
from bump import board_shift, camera_moved
from phase1_capture import LatestFrame

FPS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("source", nargs="?", default="0")
    ap.add_argument("--root", default="recordings")
    args = ap.parse_args()

    folder = os.path.join(args.root, args.name)
    if os.path.exists(folder):
        sys.exit(f"{folder} already exists. Pick another name.")
    calib = load_calibration()
    ref_img = cv2.imread("reference.png")
    if calib is None or ref_img is None:
        print("Warning: no calibration.json / reference.png here, so there is no bump warning "
              "and the recording will not be self-contained.")
    ref = prep(ref_img) if ref_img is not None else None

    stream = LatestFrame(int(args.source) if args.source.isdigit() else args.source)
    if not stream.running:
        sys.exit("Could not open the video source")
    os.makedirs(folder)
    for f in ("calibration.json", "reference.png"):
        if os.path.exists(f):
            shutil.copy(f, folder)
    with open(os.path.join(folder, "moves.txt"), "w") as f:
        f.write("# Write the moves that were really played, both sides, in order.\n"
                "# UCI (e2e4 e7e5 g1f3 ...) or SAN (e4 e5 Nf3 ...). Castling: e1g1 or O-O.\n")

    writer, frames, start, warning = None, 0, time.time(), ""
    cv2.namedWindow("recording", cv2.WINDOW_NORMAL)
    while True:
        frame = stream.read()
        if frame is None:
            cv2.waitKey(10)
            continue
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(os.path.join(folder, "video.avi"),
                                     cv2.VideoWriter_fourcc(*"MJPG"), FPS, (w, h))
            start = time.time()
        # real-time pacing: write exactly one frame per 1/FPS second, repeating if the camera is slower
        while frames < (time.time() - start) * FPS:
            writer.write(frame)
            frames += 1
            if calib is not None and ref is not None and frames % 30 == 0:
                dx, dy, resp = board_shift(prep(warp(frame, calib[1])), ref)
                warning = "CAMERA MOVED: recalibrate!" if resp > 0.05 and camera_moved(dx, dy) else ""

        view = frame.copy()
        cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
        cv2.putText(view, f"REC {frames / FPS:5.0f}s   q = stop", (55, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if warning:
            cv2.putText(view, warning, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("recording", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    writer.release()
    stream.release()
    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)
    print(f"Saved {folder}/video.avi ({frames / FPS:.0f}s).")
    print(f"Now write the real moves into {folder}/moves.txt, then run:")
    print(f"    python3 phase6/replay.py {folder}")


if __name__ == "__main__":
    main()
