"""Phase 2 (improved): calibrate so the grid fits the board even when the camera is
off to one side or the lens bends the lines a little.

1. Click the 4 outer corners of the 8x8 squares: top-left, top-right, bottom-right,
   bottom-left (as the camera sees them). A green grid appears on the camera picture,
   with 5 yellow rings: top/bottom/left/right edge middles and the board center.
2. Look at the green grid on the REAL board. Where it drifts, drag the nearest yellow
   ring (or any corner) onto the true grid-line intersection. Each point you move
   becomes red and pulls the fit toward it.
3. Press s to save when every green line sits on a real square edge.

Keys: s = save   c = clear all   r = forget dragged middle points   g = grid on/off
      i/j/k/l = nudge the selected point 1 px (up / left / down / right)   q = quit
Run from the repo root:  python3 phase2/phase2_calibrate_fine.py [camera index or URL]
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "phase1"))
sys.path.insert(0, HERE)
from board_warp import SIZE, draw_grid, load_fit, save_fit, warp
from calib_state import CalibState
from phase1_capture import LatestFrame

state = CalibState()
message = ""


def on_mouse(event, x, y, flags, param):
    global message
    if event == cv2.EVENT_LBUTTONDOWN:
        if not state.ready():
            err = state.add_corner(x, y)
            message = err or ""
        else:
            state.press(x, y)
    elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        state.drag(x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        state.release()


def draw_projected_grid(view):
    """Draw the 9 + 9 grid lines of the flat board on top of the camera picture."""
    from board_warp import project_back
    steps = np.linspace(0, SIZE, 25)
    for k in range(9):
        v = k * SIZE / 8
        for pts in ([[t, v] for t in steps], [[v, t] for t in steps]):
            line = project_back(state.matrix, pts)
            cv2.polylines(view, [np.int32(line)], False, (0, 255, 0), 1)


def main():
    global state, message
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    stream = LatestFrame(int(arg) if arg.isdigit() else arg)
    if not stream.running:
        sys.exit("Could not open the video source")

    fit = load_fit()
    if fit:
        state = CalibState.from_fit(fit)
        print("Loaded saved calibration (drag points to refine, c to start over)")

    cv2.namedWindow("camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("camera", 1280, 720)
    cv2.setMouseCallback("camera", on_mouse)
    show_grid = True
    labels = ["TL", "TR", "BR", "BL"]

    while True:
        frame = stream.read()
        if frame is None:
            cv2.waitKey(10)
            continue
        view = frame.copy()

        if state.ready():
            if show_grid:
                draw_projected_grid(view)
            for i, p in enumerate(state.pos):
                c = (int(p[0]), int(p[1]))
                if state.user[i]:
                    cv2.circle(view, c, 7, (0, 0, 255), -1)           # fixed by you: red
                else:
                    cv2.circle(view, c, 9, (0, 255, 255), 2)          # predicted: yellow ring
                if i == state.selected:
                    cv2.circle(view, c, 13, (255, 255, 0), 2)         # selected: cyan ring
            hint = "Drag points onto real grid intersections. s=save c=clear"
        else:
            n = sum(state.user[s] for s in (0, 2, 4, 6))
            for s in (0, 2, 4, 6):
                if state.user[s]:
                    p = state.pos[s]
                    cv2.circle(view, (int(p[0]), int(p[1])), 7, (0, 0, 255), -1)
            hint = f"Click corner {n + 1}/4: {labels[n]}"
        cv2.putText(view, hint, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        if message:
            cv2.putText(view, message, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("camera", view)

        if state.ready():
            flat = warp(frame, state.matrix)
            if show_grid:
                draw_grid(flat)
            cv2.namedWindow("flat board", cv2.WINDOW_NORMAL)
            cv2.imshow("flat board", flat)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            state.clear()
            message = ""
            cv2.destroyWindow("flat board")
        elif key == ord("r"):
            state.reset_extras()
        elif key == ord("g"):
            show_grid = not show_grid
        elif key == ord("s") and state.ready():
            save_fit(state.fit())
            print(f"Saved calibration.json using {len(state.fit())} points")
        elif key in (ord("i"), ord("j"), ord("k"), ord("l")):
            dx, dy = {ord("i"): (0, -1), ord("k"): (0, 1),
                      ord("j"): (-1, 0), ord("l"): (1, 0)}[key]
            state.nudge(dx, dy)

    stream.release()
    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
