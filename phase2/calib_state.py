"""Phase 2 (improved): the calibration logic, separate from any window code so it
can be tested without a camera."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from board_warp import (CORNER_SLOTS, GRID_PTS, fit_matrix, order_ok,
                        project_back)


class CalibState:
    """9 grid points. Points you clicked or dragged ('user') pull the fit toward them;
    the other points are only predictions, drawn so you can see where they should be."""

    def __init__(self):
        self.pos = [None] * 9
        self.user = [False] * 9
        self.selected = None        # last point touched (for the i/j/k/l nudge keys)
        self.dragging = None
        self.matrix = None

    # ---- building the calibration -------------------------------------------------
    def ready(self):
        return all(self.user[s] for s in CORNER_SLOTS)

    def add_corner(self, x, y):
        """Click the corners in order TL, TR, BR, BL. Returns an error string or None."""
        for s in CORNER_SLOTS:
            if not self.user[s]:
                self.pos[s], self.user[s] = (float(x), float(y)), True
                self.selected = s
                break
        if self.ready():
            if not order_ok([self.pos[s] for s in CORNER_SLOTS]):
                self.clear()
                return "Corner order looks wrong. Click TL, TR, BR, BL again."
            self.recompute()
        return None

    def fit(self):
        return [(i, *self.pos[i]) for i in range(9) if self.user[i]]

    def recompute(self):
        self.matrix = fit_matrix(self.fit())
        predicted = project_back(self.matrix, GRID_PTS)
        for i in range(9):
            if not self.user[i]:
                self.pos[i] = (float(predicted[i][0]), float(predicted[i][1]))

    # ---- fine tuning --------------------------------------------------------------
    def press(self, x, y, radius=25):
        """Mouse down: grab the nearest point if one is within `radius` pixels."""
        best, best_d = None, radius ** 2
        for i, p in enumerate(self.pos):
            if p is None:
                continue
            d = (p[0] - x) ** 2 + (p[1] - y) ** 2
            if d <= best_d:
                best, best_d = i, d
        self.dragging = self.selected = best

    def drag(self, x, y):
        if self.dragging is not None and self.ready():
            self.pos[self.dragging] = (float(x), float(y))
            self.user[self.dragging] = True
            self.recompute()

    def release(self):
        self.dragging = None

    def nudge(self, dx, dy):
        """Move the selected point by (dx, dy) pixels."""
        i = self.selected
        if i is not None and self.ready():
            self.pos[i] = (self.pos[i][0] + dx, self.pos[i][1] + dy)
            self.user[i] = True
            self.recompute()

    def reset_extras(self):
        """Forget the dragged mid/center points; keep the four corners."""
        for i in range(9):
            if i not in CORNER_SLOTS:
                self.user[i] = False
        if self.ready():
            self.recompute()

    def clear(self):
        self.__init__()

    @classmethod
    def from_fit(cls, fit):
        st = cls()
        for slot, x, y in fit:
            st.pos[int(slot)], st.user[int(slot)] = (float(x), float(y)), True
        if st.ready():
            st.recompute()
        return st
