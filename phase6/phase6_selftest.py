"""Phase 6 self-test (no camera): fake recordings go through the real replay tools.
Run from the repo root:  python3 phase6/phase6_selftest.py     (takes about a minute)
"""
import csv
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("phase2", "phase3", "phase4"):
    sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from board_reader import prep, starting_grid
from board_warp import get_matrix, warp
from bump import board_shift, camera_moved
from tracker import parse_moves
import make_demo_recording as demo

# 1. moves.txt parsing: UCI, SAN, move numbers, comments, results
moves = parse_moves("# test\n1. e4 e5 2.Nf3 Nc6\n3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0")
assert [m.uci() for m in moves][-2:] == ["e1g1", "f8e7"] and len(moves) == 10
assert [m.uci() for m in parse_moves("e2e4 e7e5 g1f3")] == ["e2e4", "e7e5", "g1f3"]
try:
    parse_moves("e4 e5 Qh5 Nc6 Qxf7 Qe2")
    raise SystemExit("an illegal move in moves.txt must be rejected")
except ValueError as e:
    assert "Qe2" in str(e)
print("moves.txt parsing OK (UCI, SAN, numbers, comments; illegal move rejected with its name)")

# 2. Camera bump detection
empty = [["."] * 8 for _ in range(8)]
M = get_matrix(demo.CORNERS)
ref = prep(warp(np.clip(demo.camera_image(empty), 0, 255).astype(np.uint8), M))
start = prep(warp(np.clip(demo.camera_image(starting_grid(), shadows=True), 0, 255).astype(np.uint8), M))
dx, dy, resp = board_shift(start, ref)
assert not camera_moved(dx, dy) and resp > 0.05, (dx, dy, resp)
shifted = cv2.warpAffine(start, np.float32([[1, 0, 6], [0, 1, -4]]), (800, 800), borderMode=cv2.BORDER_REPLICATE)
dx, dy, resp = board_shift(shifted, ref)
assert camera_moved(dx, dy) and abs(abs(dx) - 6) < 1.5 and abs(abs(dy) - 4) < 1.5, (dx, dy)
print(f"bump detection OK: unmoved camera reads ~0 px, a 6x4 px bump reads {abs(dx):.1f} x {abs(dy):.1f} px")

# 3. Fake recordings through the real command-line tools
def run(args, cwd):
    return subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)

with tempfile.TemporaryDirectory() as tmp:
    mk = os.path.join(HERE, "make_demo_recording.py")
    rp = os.path.join(HERE, "replay.py")
    for name, extra in [("normal", []), ("dim_shadows", ["--gain", "0.7", "--shadows", "--seed", "2"]),
                        ("bright", ["--gain", "1.15", "--seed", "3"])]:
        r = run([mk, f"recordings/{name}", "--plies", "10"] + extra, tmp)
        assert r.returncode == 0, r.stderr
    r = run([mk, "recordings/mistake", "--plies", "10", "--glitch", "--seed", "4"], tmp)
    assert r.returncode == 0, r.stderr

    # each good recording: everything detected, nothing false
    for name in ("normal", "dim_shadows", "bright"):
        r = run([rp, f"recordings/{name}"], tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "10/10 moves detected (100%)" in r.stdout and "false triggers 0" in r.stdout, r.stdout
        assert not os.path.exists(os.path.join(tmp, "recordings", name, "failures"))
        print(f"replay {name}: 10/10 moves, no false triggers")

    # the recording with an impossible position: detected, logged with a picture, game still scored
    r = run([rp, "recordings/mistake"], tmp)
    assert "no-legal-match 1" in r.stdout and "10/10" in r.stdout, r.stdout
    fdir = os.path.join(tmp, "recordings", "mistake", "failures")
    files = sorted(os.listdir(fdir))
    assert any(f.endswith("_flat.png") for f in files) and any(f.endswith(".txt") for f in files), files
    txt = open(os.path.join(fdir, [f for f in files if f.endswith(".txt")][0])).read()
    assert "unmatched" in txt and "what vision saw" in txt
    print(f"impossible position: reported, {len(files)} failure files saved ({files[0].split('_')[1]}...)")

    # --all: regression run over every recording, CSV report
    r = run([rp, "--all", "recordings", "--min", "0.9"], tmp)
    assert r.returncode == 0 and "OVERALL: 40/40" in r.stdout, r.stdout
    rows = list(csv.DictReader(open(os.path.join(tmp, "phase6_report.csv"))))
    assert len(rows) == 4 and all(float(x["accuracy"]) == 1.0 for x in rows)
    r = run([rp, "--all", "recordings", "--min", "1.1"], tmp)
    assert r.returncode == 1                                   # the regression gate really fails
    print("--all: 40/40 moves over 4 recordings, phase6_report.csv written, the --min gate works")
print("ALL PHASE 6 TESTS PASSED")
