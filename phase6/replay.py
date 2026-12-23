"""Phase 6: replay recorded games offline and measure how well the vision works.

A recording is a folder:  video.avi  calibration.json  reference.png  moves.txt
(record_game.py makes the first three; you write moves.txt after the game).

    python3 phase6/replay.py recordings/game1
    python3 phase6/replay.py --all recordings          # every recording = regression test

Prints accuracy, false triggers and delays; saves the frame + grid of every failure to
<recording>/failures/ so you can see what went wrong; --all also writes phase6_report.csv.
Exit code 1 if accuracy is below --min, so it can guard against regressions.
"""
import argparse
import csv
import glob
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("phase2", "phase3", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from board_reader import grid_to_text, prep, read_grid
from board_warp import SQ, draw_grid, load_calibration, warp
from bump import board_shift, camera_moved
from motion import StabilityDetector
from tracker import Tracker, parse_moves

FAIL_KINDS = ("wrong", "unmatched", "ambiguous")


def find_video(folder):
    for name in ("video.avi", "video.mp4", "video.mov"):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    hits = glob.glob(os.path.join(folder, "*.avi")) + glob.glob(os.path.join(folder, "*.mp4"))
    return hits[0] if hits else None


def save_failure(folder, index, frame_no, fps, event, frame, flat, grid, truth_next):
    out = os.path.join(folder, "failures")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"{index:02d}_frame{frame_no:06d}_{event['kind']}")
    view = draw_grid(flat.copy(), labels=False)
    for r in range(8):
        for c in range(8):
            if grid[r][c] != ".":
                cv2.putText(view, grid[r][c].upper(), (c * SQ + 35, r * SQ + 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
    cv2.imwrite(stem + "_flat.png", view)
    cv2.imwrite(stem + "_camera.jpg", frame)
    lines = [f"kind: {event['kind']}", f"frame: {frame_no}  time: {frame_no / fps:.1f}s",
             f"move that really happened next: {truth_next.uci() if truth_next else 'none (game over)'}"]
    if "move" in event:
        lines.append(f"vision reported: {event['move'].uci()}")
    lines.append("squares that differ from the expected position: "
                 + ", ".join(f"{s}({o}->{n})" for s, o, n in event["changes"]))
    lines += ["", "what vision saw:", grid_to_text(grid)]
    with open(stem + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")


def replay_recording(folder, verbose=True):
    video = find_video(folder)
    calib = load_calibration(os.path.join(folder, "calibration.json"))
    ref_img = cv2.imread(os.path.join(folder, "reference.png"))
    moves_path = os.path.join(folder, "moves.txt")
    if not (video and calib and ref_img is not None and os.path.exists(moves_path)):
        raise SystemExit(f"{folder}: needs a video, calibration.json, reference.png and moves.txt")
    with open(moves_path) as f:
        truth = parse_moves(f.read())
    if not truth:
        raise SystemExit(f"{moves_path} has no moves yet. Write the moves that were played.")

    matrix = calib[1]
    ref = prep(ref_img)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = StabilityDetector()
    tracker = Tracker(truth)

    counts = {k: 0 for k in ("correct", "wrong", "unmatched", "ambiguous", "gated", "after_end")}
    totals, settles, failures_saved = [], [], 0
    max_shift, first_motion, frame_no = 0.0, None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        flat = warp(frame, matrix)
        gray = prep(flat)
        settled = detector.update(gray)
        if detector.still == 0 and first_motion is None:
            first_motion = frame_no
        if not settled:
            continue

        grid, _ = read_grid(flat, ref)
        dx, dy, resp = board_shift(gray, ref)
        if resp > 0.05:
            max_shift = max(max_shift, abs(dx), abs(dy))
        event = tracker.feed(grid)
        kind = event["kind"]
        if kind in counts:
            counts[kind] += 1
        if kind == "correct":
            last_motion = frame_no - detector.still
            totals.append((frame_no - (first_motion if first_motion is not None else last_motion)) / fps)
            settles.append((frame_no - last_motion) / fps)
            first_motion = None
            if verbose:
                print(f"  {tracker.k:3d}/{len(truth)}  {event['move'].uci():6s}  at {frame_no / fps:6.1f}s"
                      f"{'  (one doubtful square)' if event['fuzzy'] else ''}")
        elif kind in FAIL_KINDS:
            failures_saved += 1
            nxt = truth[tracker.k] if tracker.k < len(truth) else None
            save_failure(folder, failures_saved, frame_no, fps, event, frame, flat, grid, nxt)
            if verbose:
                extra = f"saw {event['move'].uci()}, expected {event['expected'].uci()}" if kind == "wrong" else \
                        "squares " + ", ".join(s for s, _, _ in event["changes"])
                print(f"  !! {kind}: {extra}  at {frame_no / fps:.1f}s  (saved to failures/)")
    cap.release()

    n = len(truth)
    result = {
        "name": os.path.basename(os.path.normpath(folder)), "moves": n,
        "correct": tracker.k, "missed": n - tracker.k,
        "false_triggers": counts["wrong"], "unmatched": counts["unmatched"],
        "ambiguous": counts["ambiguous"], "accuracy": tracker.k / n,
        "delay_hand_to_move_s": sum(totals) / len(totals) if totals else 0.0,
        "delay_still_to_move_s": sum(settles) / len(settles) if settles else 0.0,
        "max_camera_shift_px": round(max_shift, 1), "seconds": round(frame_no / fps, 1),
    }
    result["camera_bumped"] = camera_moved(max_shift, 0)
    return result


def print_result(r):
    print(f"{r['name']}: {r['correct']}/{r['moves']} moves detected ({100 * r['accuracy']:.0f}%), "
          f"missed {r['missed']}, false triggers {r['false_triggers']}, "
          f"no-legal-match {r['unmatched']}, ambiguous {r['ambiguous']}")
    print(f"   delay: {r['delay_hand_to_move_s']:.1f}s from first hand movement to the detected move, "
          f"{r['delay_still_to_move_s']:.1f}s after the board went still")
    if r["camera_bumped"]:
        print(f"   WARNING: the board looks shifted by up to {r['max_camera_shift_px']} px: the camera may have moved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a recording folder, or with --all a folder of recordings")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--min", type=float, default=0.95, help="minimum accuracy (exit code 1 below it)")
    args = ap.parse_args()

    if args.all:
        folders = sorted(d for d in glob.glob(os.path.join(args.path, "*")) if os.path.isdir(d)
                         and find_video(d) and os.path.exists(os.path.join(d, "moves.txt")))
        if not folders:
            sys.exit(f"No recordings (video + moves.txt) found in {args.path}")
    else:
        folders = [args.path]

    results = []
    for folder in folders:
        print(f"Replaying {folder} ...")
        results.append(replay_recording(folder, verbose=not args.all))
        print_result(results[-1])

    if args.all:
        total = sum(r["moves"] for r in results)
        right = sum(r["correct"] for r in results)
        print(f"\nOVERALL: {right}/{total} moves detected ({100 * right / total:.1f}%) in {len(results)} recordings")
        with open("phase6_report.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print("wrote phase6_report.csv")
        overall = right / total
    else:
        overall = results[0]["accuracy"]
    sys.exit(0 if overall >= args.min else 1)


if __name__ == "__main__":
    main()
