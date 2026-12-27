"""LabVIEW 觸覺迷宮接收器與離線 A* 規劃。只讀取資料，不傳送機器人指令。"""

import csv
import heapq
import math
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


HOST, PORT = "192.168.10.224", 5005
PROBE_RADIUS_MM = 0.5
NORMAL_SIGN = 1  # +1 指向牆面，-1 指向探針
HEADER = ("id", "t_s", "x_mm", "y_mm", "contact", "side", "nx", "ny")
LOG_DIR = Path(__file__).resolve().parent / "maze_logs"
MAX_CELLS = 1_500_000
MAX_SAMPLES = 1_000_000  # 逐條限制，避免輸入錯誤時耗盡記憶體
SQRT2 = math.sqrt(2)


# ---------- 原始量測和接觸位置 ----------

def parse_row(fields):
    """只接受 LabVIEW 的八欄數字。無效 Normal 仍可保留 TCP 位置。"""
    if len(fields) != 8:
        raise ValueError("需要八欄 ID, Time, X, Y, Contact, Side, Nx, Ny")
    row = tuple(map(float, fields))
    if (not all(map(math.isfinite, row[:4])) or row[4] not in (0, 1)
            or row[5] not in (1, -1)):
        raise ValueError("請確認 XY、Contact (0/1) 和 Side (1/-1)")
    return row


def reversed_normals(xy, hit, unit, side, radius, gap):
    """以 XY 移動方向的左、右側判斷 Normal。兩段切線都明顯指向反側才修正。"""
    if not len(hit) or len(xy) < 3 or not radius:
        return np.zeros(len(hit), dtype=bool)
    # 取實際走過的弧長，避免速度或取樣頻率改變時，以固定筆數估計的切線失準。
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0., np.cumsum(ds)]
    span = max(2 * radius, 0.5)  # 每邊約一個探針直徑，單位 mm
    lo = np.maximum(0, np.searchsorted(s, s[hit]-span, side="right")-1)
    hi = np.minimum(len(xy)-1, np.searchsorted(s, s[hit]+span))
    mid = np.searchsorted(s, (s[hi]+s[lo])/2)
    a, b = xy[mid]-xy[lo], xy[hi]-xy[mid]
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cuts = np.r_[0, np.cumsum(ds > gap)]
    # 跳點、停滯、急轉或折返時保留量測值，不跨缺口推算。
    stable = ((cuts[lo] == cuts[hi]) & (la >= span*.2) & (lb >= span*.2)
              & (np.sum(a*b, axis=1) > .5*la*lb))

    def opposite(tangent, length):
        cross = tangent[:, 0]*unit[:, 1] - tangent[:, 1]*unit[:, 0]
        return side * cross < -.4 * length
    return stable & opposite(a, la) & opposite(b, lb)


def prepare_samples(rows, radius, sign, live=False, edits=(), correct=True, gap=5.):
    """保留原始列號，編輯只套用在建圖用的副本。ID 可能重複，不能當作索引。"""
    data = np.asarray(rows, dtype=float).reshape(-1, 8)
    empty = (data[:, :5] == 0).all(axis=1) & (data[:, 6:] == 0).all(axis=1)
    omit = {kind: np.zeros(len(data), dtype=bool) for kind in ("tcp", "wall")}
    for kind, indices in edits:
        omit[kind][indices] = True
    removed = {"origin": [data[empty, 2:4]], "entry": [], "exit": [], "manual": []}
    passes, row_ids, corrected = [], [], 0
    for side in (1, -1):
        ids = np.flatnonzero((data[:, 5] == side) & ~empty)
        if not live:
            # 先確定原始接觸範圍。手動刪掉首末點時，避免連帶裁掉整段軌跡。
            touch = np.flatnonzero(data[ids, 4] == 1)
            start, stop = (touch[0], touch[-1]+1) if len(touch) else (len(ids), len(ids))
            removed["entry"].append(data[ids[:start], 2:4])
            removed["exit"].append(data[ids[stop:], 2:4])
            ids = ids[start:stop]
        skip = omit["tcp"][ids]
        removed["manual"].append(data[ids[skip], 2:4])
        ids = ids[~skip]
        part = data[ids]
        xy, normal = part[:, 2:4], part[:, 6:8]
        length = np.hypot(normal[:, 0], normal[:, 1])
        hit = np.flatnonzero((part[:, 4] == 1) & np.isfinite(length) & (length > 1e-9))
        unit = normal[hit] / length[hit, None]
        # 紅點可獨立排除，保留同一筆可信的 TCP 位置。
        skip = omit["wall"][ids[hit]]
        if correct:
            reverse = reversed_normals(xy, hit, unit, side, radius, gap)
            unit[reverse] *= -1
            corrected += np.count_nonzero(reverse & ~skip)
        wall = xy[hit] + sign * radius * unit
        removed["manual"].append(wall[skip])
        passes.append((xy, wall[~skip], hit[~skip]))
        row_ids.append(ids)
    removed = {k: np.vstack(v) if v else np.empty((0, 2)) for k, v in removed.items()}
    return passes, row_ids, removed, corrected


def split_passes(rows, radius, sign, live=False):
    """取得兩側軌跡及三類自動排除的筆數。"""
    passes, _, removed, _ = prepare_samples(rows, radius, sign, live)
    return passes, tuple(len(removed[k]) for k in ("origin", "entry", "exit"))


@dataclass
class Grid:
    origin: np.ndarray          # 左下角的實際 XY 座標，單位 mm
    step: float
    free: np.ndarray           # 索引順序為 [列 y, 欄 x]，True 才能走
    clearance: np.ndarray      # 扣掉探針半徑後，格心距離推估邊界的保守估值
    gates: tuple

    def center(self, rc):
        return self.origin + (np.asarray(rc)[..., ::-1] + 0.5) * self.step

    def cell(self, xy):
        col, row = np.floor((np.asarray(xy) - self.origin) / self.step).astype(int)
        if 0 <= row < self.free.shape[0] and 0 <= col < self.free.shape[1] and self.free[row, col]:
            return int(row), int(col)
        return None


def build_grid(passes, use_wall, step, radius, margin, gap):
    """沿兩趟軌跡封口，僅開放整格都落在推估通道內且留距足夠的格子。"""
    bounds = []
    for name, (xy, wall, hit) in zip(("左", "右"), passes):
        edge = wall if use_wall else xy
        if len(edge) < 2:
            raise ValueError(f"{name}側有效點不足，請先完成兩趟量測。")
        # 接觸中斷時也計入實際移動距離，避免把整段支路直接補成一條直線。
        jumps = np.linalg.norm(np.diff(edge, axis=0), axis=1)
        if use_wall:
            travel = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            jumps = np.maximum(jumps, np.diff(travel[hit]))
            jumps = np.r_[jumps, travel[hit[0]], travel[-1] - travel[hit[-1]]]
        if jumps.max() > gap:
            raise ValueError(f"{name}側缺口 {jumps.max():.2f} mm 超過上限 {gap:g} mm。"
                             "請檢查資料或切換建圖來源。")
        bounds.append(edge)
    left, right = bounds
    # 支援右趟從出口走回入口。僅調整整趟方向，不以時間或最近點配對。
    def ends_cost(b):
        return np.linalg.norm(left[0]-b[0]) + np.linalg.norm(left[-1]-b[-1])
    if ends_cost(right[::-1]) < ends_cost(right):
        right = right[::-1]
    gates = tuple(np.array([left[i], right[i]]) for i in (0, -1))
    ring = np.vstack((left, right[::-1], left[:1]))
    origin = np.floor(ring.min(axis=0) / step) * step - 2 * step
    size = np.ceil((ring.max(axis=0) - origin) / step) + 2
    if not np.isfinite(size).all() or np.prod(size) > MAX_CELLS:
        raise ValueError("網格過大，請加大格距或檢查座標單位是否為 mm。")
    width, height = map(int, size)

    # 多邊形之外視為未知，禁止 A* 從迷宮外圍繞過牆面。
    pixels = np.rint((ring - origin) / step - 0.5).astype(int)
    image = Image.new("L", (width, height))
    ImageDraw.Draw(image).polygon([tuple(p) for p in pixels.tolist()], fill=1)
    rr, cc = np.nonzero(np.asarray(image))
    if len(rr) == 0:
        raise ValueError("輪廓無法封閉，請檢查左右軌跡。")

    # 沿邊界每隔至多 1/4 格取樣，近似距離再扣 1/8 格以補償取樣誤差。
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    if arc[-1] < step or arc[-1] / step > 500_000:
        raise ValueError("軌跡長度不合理，請檢查座標或格距。")
    s = np.arange(0, arc[-1], step / 4)
    samples = np.column_stack([np.interp(s, arc, v) for v in ring.T])
    tree = cKDTree(samples)
    centers = origin + (np.column_stack([cc, rr]) + 0.5) * step
    distance = tree.query(centers)[0]
    # 紅點是實體牆面，需要扣除半徑。藍綠點已是探針中心的邊界。
    clearance = np.full((height, width), -np.inf)
    clearance[rr, cc] = distance - step / 8 - (radius if use_wall else 0)
    free = clearance > margin + step / SQRT2
    if not free.any():
        raise ValueError("沒有可通行的格子，請檢查兩趟輪廓、半徑及格距。")
    return Grid(origin, step, free, clearance, gates)


# ---------- 八方向 A* ----------

def astar(grid, start, goal, conservative):
    """激進模式最小化網格路長。保守模式額外懲罰靠牆格。"""
    free, cell = grid.free, grid.step
    h, w = free.shape
    for r, c in (start, goal):
        if not (0 <= r < h and 0 <= c < w and free[r, c]):
            raise ValueError("起點或終點在不可通行區。")
    if start == goal:
        raise ValueError("起點和終點在同一格，請重新選取。")
    weight = np.ones_like(grid.clearance)
    if conservative:
        d = grid.clearance[free]
        scale = max(cell, float(np.percentile(d, 85)))
        weight[free] += (scale / (d + cell / 2)) ** 2

    def heuristic(r, c):
        # 八方向的無障礙最短距離，兩種模式都不會高估剩餘成本。
        a, b = abs(goal[0]-r), abs(goal[1]-c)
        return cell * (max(a, b) + (SQRT2 - 1) * min(a, b))

    moves = ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1))
    costs = np.full(free.shape, np.inf)
    costs[start] = 0
    parent = np.full(free.shape, -1, dtype=np.int32)
    queue = [(heuristic(*start), 0., *start)]
    while queue:
        _, cost, r, c = heapq.heappop(queue)
        if cost > costs[r, c]:
            continue
        if (r, c) == goal:
            path = [goal]
            while path[-1] != start:
                path.append(divmod(int(parent[path[-1]]), w))
            return np.array(path[::-1])
        for dr, dc in moves:
            y, x = r + dr, c + dc
            if not (0 <= y < h and 0 <= x < w and free[y, x]):
                continue
            if dr and dc and not (free[y, c] and free[r, x]):
                continue  # 不從兩格障礙物的對角縫隙穿過
            length = cell * (SQRT2 if dr and dc else 1)
            new_cost = cost + length * (weight[r, c] + weight[y, x]) / 2
            if new_cost < costs[y, x]:
                costs[y, x] = new_cost
                parent[y, x] = r * w + c
                heapq.heappush(queue, (new_cost + heuristic(y, x), new_cost, y, x))
    raise ValueError("起點與終點不連通。請檢查窄道、缺口或格距。")


# ---------- 固定週期的 XY 參考軌跡 ----------

def sample_spacing(hz, speed):
    if not (math.isfinite(hz) and hz > 0 and math.isfinite(speed) and speed > 0):
        raise ValueError("更新頻率和速度都必須是大於 0 的數字。")
    step = speed / hz
    if not math.isfinite(step) or step <= 0:
        raise ValueError("請檢查更新頻率與速度的比例。")
    return step


def interpolate_route(xy, hz, speed):
    """按整條折線的累積弧長取樣。第一列是 t=0，末列精確落在終點。"""
    step = sample_spacing(hz, speed)
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("路徑需要至少兩筆有效 XY 座標。")
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    xy = xy[np.r_[True, ds > 0]]
    if len(xy) < 2:
        raise ValueError("路徑總長度必須大於 0。")
    arc = np.r_[0., np.cumsum(ds[ds > 0])]
    periods = float(arc[-1]) / step
    if not math.isfinite(periods) or periods > MAX_SAMPLES - 1:
        raise ValueError(f"單條軌跡超過 {MAX_SAMPLES:,} 列，請檢查速度與頻率。")
    # 正好整除時消除浮點誤差，避免終點重複一列。
    if math.isclose(periods, round(periods), rel_tol=1e-12, abs_tol=1e-10):
        periods = round(periods)
    distance = np.arange(max(1, math.ceil(periods)) + 1, dtype=float) * step
    distance[-1] = arc[-1]
    return np.column_stack([np.interp(distance, arc, axis) for axis in xy.T])


def check_track(grid, points):
    """檢查相鄰輸出點的直線所穿越的格子，避免低頻取樣直接切過牆角。"""
    xy = (points - grid.origin) / grid.step
    cells = np.floor(xy).astype(int)
    x, y = cells.T
    h, w = grid.free.shape
    if ((x < 0) | (x >= w) | (y < 0) | (y >= h)).any() or not grid.free[y, x].all():
        raise ValueError("軌跡含有不可通行的格子。")
    # 同一格內的線段不用檢查，其餘依穿越水平、垂直格線的先後順序前進。
    for i in np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1)):
        c, r = cells[i]
        end_c, end_r = cells[i+1]
        x0, y0 = xy[i]
        dx, dy = xy[i+1] - xy[i]
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        while c != end_c or r != end_r:
            tx = (c + (sx > 0) - x0) / dx if c != end_c else math.inf
            ty = (r + (sy > 0) - y0) / dy if r != end_r else math.inf
            cross_x, cross_y = tx <= ty + 1e-10, ty <= tx + 1e-10
            if (cross_x and not grid.free[r, c+sx]) or (cross_y and not grid.free[r+sy, c]):
                raise ValueError("取樣間隔會切過障礙物，請提高頻率或降低速度。")
            c += sx if cross_x else 0
            r += sy if cross_y else 0
            if not grid.free[r, c]:
                raise ValueError("取樣間隔會切過障礙物，請提高頻率或降低速度。")


def save_routes(folder, coordinates):
    """固定使用路線名稱，僅寫入 X,Y（mm），不加標題。"""
    paths = {}
    for mode, name in ((True, "conservative"), (False, "aggressive")):
        xy = np.asarray(coordinates[mode], dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError("路徑需要至少兩筆有效 XY 座標。")
        paths[mode] = Path(folder) / f"{name}.csv"
    existing = [p.name for p in paths.values() if p.exists()]
    if existing and not messagebox.askyesno("確認覆蓋", f"{'、'.join(existing)} 已存在，要覆蓋嗎？"):
        return None
    for mode, path in paths.items():
        with path.open("w" if path.name in existing else "x", newline="", encoding="ascii") as file:
            out = csv.writer(file)
            for xy in coordinates[mode]:
                out.writerow([f"{v:.6f}".rstrip("0").rstrip(".") for v in xy])
    return paths


# ---------- 介面 ----------

PAPER = "#ffffff"
BG = "#eef2f6"
INK = "#192f42"
MUTED = "#546879"
ACCENT = "#006e70"
LEFT, RIGHT, WALL = "#1775c5", "#18824a", "#e43139"
ROUTES = {True: ("保守", "#603ac6", "-"), False: ("激進", "#c75a00", "--")}
REMOVED = {"origin": ("原點", "#677482"), "entry": ("入口", "#c46200"),
           "exit": ("出口", "#8252ba"), "manual": ("手動", "#b21b71")}


class Planner:
    def __init__(self, root, host=HOST, port=PORT):
        self.root, self.host, self.port = root, host, port
        self.server = self.conn = self.log = None
        self.rows, self.bad, self.last_draw = [], 0, 0.
        self.drawn = None
        self.edits = []
        self.editing, self.drag = False, None
        self.passes, self.row_ids, self.removed, _ = prepare_samples([], PROBE_RADIUS_MM, NORMAL_SIGN)
        self.show_removed = {k: tk.BooleanVar(value=k != "origin") for k in REMOVED}
        self.grid = self.job = self.log_path = None
        self.ends, self.paths, self.pick = [None, None], {}, 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.source = tk.StringVar(value="tcp")
        self.flip = tk.BooleanVar(value=NORMAL_SIGN < 0)
        self.correct = tk.BooleanVar(value=True)
        self.samples = tk.StringVar(value="全部量測點")
        self.lines = tk.BooleanVar(value=True)
        self.show_route = {k: tk.BooleanVar(value=True) for k in ROUTES}
        self.hz = tk.StringVar(value="100")
        self.speed = tk.StringVar(value="5")
        self.tracks, self.track_source = {}, None
        self.track_hz, self.track_speed, self.duration = 0., 0., 0.
        self.play_time = tk.DoubleVar(value=0.)
        self.play_job = self.started = None
        self.markers, self.background = {}, None
        self.inputs, self.metrics = {}, {}
        root.title("觸覺迷宮  |  XY 地圖與 A* 路徑規劃")
        root.geometry(f"{min(1240, root.winfo_screenwidth()-36)}x{min(820, root.winfo_screenheight()-84)}")
        root.minsize(960, 670)
        root.configure(bg=BG)
        self.layout()
        for var in [*self.inputs.values(), self.source, self.flip, self.correct]:
            var.trace_add("write", self.changed)
        for var in (self.hz, self.speed):
            var.trace_add("write", self.motion_changed)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.listen()
        self.root.after(40, self.poll)

    def layout(self):
        def frame(parent, bg=PAPER, **kw):
            return tk.Frame(parent, bg=bg, **kw)

        def label(parent, value, size=14, color=INK, bold=False, **kw):
            return tk.Label(parent, text=value, bg=parent["bg"], fg=color,
                            font=("Microsoft JhengHei UI", -size, "bold" if bold else "normal"),
                            anchor="w", **kw)

        def button(parent, title, fn, primary=False):
            return tk.Button(parent, text=title, command=fn, font=("Microsoft JhengHei UI", -14, "bold"),
                             bg=ACCENT if primary else "#e7eff3", fg=PAPER if primary else INK,
                             relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
                             activebackground="#cee5e7", activeforeground=INK)

        def check(parent, title, var, fn=None, color=INK):
            return tk.Checkbutton(parent, text=title, variable=var, command=fn, bg=PAPER,
                                  activebackground=PAPER, fg=color, anchor="w", cursor="hand2",
                                  font=("Microsoft JhengHei UI", -13, "bold"), bd=0)

        bar = frame(self.root, "#163245", padx=18, pady=12)
        bar.pack(fill="x")
        label(bar, "觸覺迷宮   /   A* 路徑規劃", 19, PAPER, True).pack(side="left")
        self.connection = label(bar, "", 13, "#a4e6df")
        self.connection.pack(side="left", padx=24)
        self.listen_btn = button(bar, "開始接收", self.toggle, True)
        self.listen_btn.pack(side="right")

        self.status = label(self.root, "", 14, MUTED)
        self.status.pack(side="bottom", fill="x", padx=18, pady=(0, 10))
        panel = frame(self.root, width=300)
        panel.pack(side="right", fill="y", padx=(0, 12), pady=12)
        panel.pack_propagate(False)
        side = frame(panel)
        side.pack(fill="both", expand=True, padx=16, pady=12)
        chart = frame(self.root)
        chart.pack(fill="both", expand=True, padx=12, pady=12)
        legend = frame(chart)
        legend.pack(fill="x", padx=14, pady=(12, 1))
        for title, color in [("● 左牆 TCP", LEFT), ("● 右牆 TCP", RIGHT), ("● 接觸牆面", WALL)]:
            label(legend, title, 13, color, True).pack(side="left", padx=(0, 12))
        check(legend, "格線", self.lines, self.mesh).pack(side="right")
        visibility = ttk.Combobox(legend, textvariable=self.samples, state="readonly", width=12,
                                  values=("全部量測點", "只顯示建圖來源", "隱藏量測點"))
        visibility.pack(side="right", padx=10)
        visibility.bind("<<ComboboxSelected>>", lambda _: self.draw_points())
        self.visibility = visibility
        self.info = label(chart, "", 13, MUTED)
        self.info.pack(fill="x", padx=15, pady=(5, 0))
        review = frame(chart)
        review.pack(fill="x", padx=11, pady=(3, 0))
        self.removed_checks = {}
        for key, (name, color) in REMOVED.items():
            item = check(review, f"× {name} 0", self.show_removed[key], self.refresh, color)
            item.pack(side="left")
            self.removed_checks[key] = item
        self.undo_btn = button(review, "復原", self.undo_edit)
        self.edit_btn = button(review, "刪除 TCP", self.toggle_edit)
        for btn in (self.undo_btn, self.edit_btn):
            btn.config(padx=8, pady=3)
            btn.pack(side="right", padx=3)
        self.fig = Figure(figsize=(7, 5), dpi=100, facecolor=PAPER)
        self.fig.subplots_adjust(left=.115, right=.965, top=.96, bottom=.12)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart)
        tools = frame(chart, "#f0f0f0")
        tools.pack(side="bottom", fill="x")
        self.export_btn = button(tools, "產生兩份軌跡 CSV", self.export, True)
        self.export_btn.pack(side="right", padx=8)
        self.toolbar = NavigationToolbar2Tk(self.canvas, tools, pack_toolbar=False)
        self.toolbar.pack(side="left", fill="x", expand=True)

        # 兩條路線使用同一個時鐘。這兩個輸入只影響取樣，不必重算 A*。
        strip = frame(chart, "#edf5f6", padx=10, pady=6)
        strip.pack(side="bottom", fill="x")
        controls = frame(strip, strip["bg"])
        controls.pack(fill="x")
        for title, var, unit, inc in [("更新頻率", self.hz, "Hz", 10),
                                      ("共用速度", self.speed, "mm/s", .5)]:
            label(controls, title, 13, INK, True).pack(side="left")
            ttk.Spinbox(controls, textvariable=var, from_=.001, to=1e6, increment=inc,
                        width=7, justify="right", font=("Consolas", -14)).pack(side="left", padx=4)
            label(controls, unit, 13, MUTED).pack(side="left", padx=(0, 10))
        self.play_btn = button(controls, "預覽", self.toggle_play, True)
        self.rewind_btn = button(controls, "回起點", self.rewind)
        for btn in (self.rewind_btn, self.play_btn):
            btn.config(padx=9, pady=2)
            btn.pack(side="right", padx=2)
        self.step_info = label(controls, "", 12, MUTED)
        self.step_info.pack(side="left")
        timeline = frame(strip, strip["bg"])
        timeline.pack(fill="x", pady=(4, 0))
        self.clock_label = label(timeline, "0.00 s", 13, INK, True, width=9)
        self.clock_label.pack(side="left")
        self.scrub = ttk.Scale(timeline, from_=0, to=1, variable=self.play_time,
                               command=self.seek, orient="horizontal")
        self.scrub.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.timing = {}
        for key, (name, color, _) in ROUTES.items():
            item = self.timing[key] = label(timeline, name + " —", 13, color, True)
            item.pack(side="left", padx=(7, 0))
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.canvas.mpl_connect("motion_notify_event", self.drag_move)
        self.canvas.mpl_connect("button_release_event", self.drag_end)
        self.root.bind("<Escape>", lambda _: self.cancel_edit())
        self.canvas.mpl_connect("scroll_event", self.zoom)
        self.canvas.mpl_connect("resize_event", lambda _: self.mesh())
        self.canvas.mpl_connect("draw_event", self.cache_plot)

        label(side, "01   建立網格", 16, INK, True).pack(fill="x")
        choices = frame(side)
        choices.pack(fill="x", pady=(5, 7))
        for text, value in [("藍綠 TCP", "tcp"), ("紅色接觸點", "wall")]:
            tk.Radiobutton(choices, text=text, value=value, variable=self.source,
                           bg=PAPER, activebackground=PAPER, fg=INK, cursor="hand2",
                           font=("Microsoft JhengHei UI", -14)).pack(side="left", padx=(0, 8))
        settings = []
        for key, title, default, increment in [
                ("step", "每格大小", .25, .05), ("radius", "探針半徑", PROBE_RADIUS_MM, .05),
                ("margin", "額外留距", .25, .05), ("gap", "最大補點缺口", 5., .5)]:
            row = frame(side)
            row.pack(fill="x", pady=3)
            settings.append(row)
            label(row, title).pack(side="left")
            label(row, "mm", 13, MUTED).pack(side="right", padx=(8, 1))
            var = self.inputs[key] = tk.StringVar(value=str(default))
            ttk.Spinbox(row, textvariable=var, width=8, from_=0 if key in ("radius", "margin") else .01,
                        to=1000., increment=increment, justify="right", format="%.2f",
                        font=("Consolas", -15)).pack(side="right", ipady=2)
        invert = frame(side)
        invert.pack(fill="x", pady=(3, 7))
        check(invert, "修正反向紅點", self.correct).pack(side="left")
        check(invert, "整體反轉", self.flip).pack(side="left", padx=8)
        self.build_btn = button(side, "建立 / 更新網格", self.build)
        self.build_btn.pack(fill="x")
        self.grid_info = label(side, "尚未建立網格", 13, MUTED)
        self.grid_info.pack(fill="x", pady=(5, 0))

        dividers = []
        def section(title):
            rule = frame(side, "#dfe6eb", height=1)
            rule.pack(fill="x", pady=10)
            dividers.append(rule)
            label(side, title, 16, INK, True).pack(fill="x", pady=(0, 5))

        section("02   在圖上選點")
        self.pick_btn = []
        for i in range(2):
            b = button(side, "", lambda j=i: self.select(j))
            b.pack(fill="x", pady=2)
            self.pick_btn.append(b)
        section("03   比較 A* 路徑")
        self.run_btn = button(side, "計算兩種 A*", self.plan, True)
        self.run_btn.pack(fill="x", pady=(0, 7))
        table = frame(side)
        table.pack(fill="x")
        for col, heading in enumerate(["路線", "路長 (mm)", "最小餘距 (mm)"]):
            table.columnconfigure(col, weight=1)
            label(table, heading, 13, MUTED).grid(row=0, column=col, sticky="e" if col else "w")
        for row, (key, (title, color, _)) in enumerate(ROUTES.items(), 1):
            check(table, title, self.show_route[key], lambda: self.refresh(keep_view=True), color
                  ).grid(row=row, column=0, sticky="w", pady=2)
            self.metrics[key] = [label(table, "", 14, INK, True) for _ in (1, 2)]
            for col, item in enumerate(self.metrics[key], 1):
                item.grid(row=row, column=col, sticky="e", padx=3)

        hint = label(side, "保守模式優先保持與牆面的距離。\n激進模式優先縮短網格路長。", 13, MUTED, justify="left")
        def fit(event):
            if event.widget is not self.root:
                return
            compact = event.height < 765
            bar.config(pady=6 if compact else 12)
            side.pack_configure(pady=5 if compact else 12)
            choices.pack_configure(pady=0 if compact else (5, 7))
            invert.pack_configure(pady=0 if compact else (3, 7))
            for row in settings:
                row.pack_configure(pady=1 if compact else 3)
            for separator in dividers:
                separator.pack_configure(pady=4 if compact else 10)
            for b in [self.build_btn, self.run_btn, *self.pick_btn]:
                b.config(pady=2 if compact else 6)
            if event.height >= 806:
                hint.pack(fill="x", pady=(12,0))
            else:
                hint.pack_forget()
        self.root.bind("<Configure>", fit)
        self.refresh()

    def note(self, msg, error=False):
        self.status.config(text=msg, fg="#ae3b22" if error else MUTED)

    def params(self):
        try:
            step, radius, margin, gap = [float(v.get()) for v in self.inputs.values()]
            if not (0.01 <= step <= 1000 and 0 <= radius <= 1000 and
                    0 <= margin <= 1000 and 0 < gap <= 1000):
                raise ValueError()
        except ValueError:
            raise ValueError("請輸入有效的 mm 數值，格距至少 0.01，缺口上限需大於 0。")
        return step, radius, margin, gap

    def changed(self, variable=None, *_):
        # 改參數時立刻作廢舊路徑。建圖完成後會重新檢查原本的起點和終點。
        self.cancel_edit()
        self.grid, self.paths = None, {}
        if self.job:
            self.job.cancel()
            self.job = None
        try:
            self.update_passes()
        except ValueError as err:
            self.note(str(err), True)
            self.refresh()
            return
        # 放大後切換修正開關，維持相同視野以比對局部紅點。
        compare = variable in (str(self.correct), str(self.flip))
        self.refresh(keep_view=compare and not self.server and bool(self.rows))
        if self.server:
            self.note("接收左右兩趟後按「結束接收」，程式會自動修整入口和出口。")
        elif compare and self.rows:
            self.note("局部修正以行進方向判斷左右牆，急轉處保留量測值。「整體反轉」會再翻轉所有紅點。")
        elif self.rows and not self.missing_sides():
            self.note("設定已變更，請更新網格。")

    def update_passes(self):
        _, radius, _, gap = self.params()
        self.passes, self.row_ids, self.removed, corrected = prepare_samples(
            self.rows, radius, -1 if self.flip.get() else 1, self.server is not None,
            self.edits, self.correct.get(), gap)
        info = (f"左 {len(self.passes[0][0]):,}   ·   右 {len(self.passes[1][0]):,}"
                f"   ·   接觸 {sum(len(p[1]) for p in self.passes):,}   ·   反向修正 {corrected:,}"
                "   |   勾選下方項目顯示排除點")
        for k, item in self.removed_checks.items():
            item.config(text=f"× {REMOVED[k][0]} {len(self.removed[k]):,}")
        if self.bad:
            info += f"   ·   格式錯誤 {self.bad:,}"
        self.info.config(text=info)

    def missing_sides(self):
        return "、".join(name for name, (xy, _, _) in zip(("左側", "右側"), self.passes)
                        if len(xy) < 2)

    def buttons(self):
        idle = not self.job and not self.server
        ready = idle and not self.editing
        self.visibility.configure(state="disabled" if self.editing else "readonly")
        wall = self.source.get() == "wall"
        editable = idle and any(len(p[int(wall)]) for p in self.passes)
        self.edit_btn.config(text="取消選取" if self.editing else ("刪除紅點" if wall else "刪除 TCP"),
                             state="normal" if editable else "disabled")
        self.undo_btn.config(state="normal" if ready and self.edits else "disabled")
        missing = self.missing_sides()
        self.build_btn.config(state="normal" if ready and not missing else "disabled")
        for i, btn in enumerate(self.pick_btn):
            xy = self.ends[i]
            loc = "點選位置" if xy is None else f"({xy[0]:.3f}, {xy[1]:.3f})"
            active = self.pick == i and self.grid is not None
            btn.config(text=["S   起點    ", "G   終點    "][i] + loc,
                       bg="#bee9e5" if active else "#edf2f5",
                       state="normal" if ready and self.grid is not None else "disabled")
        ok = ready and self.grid is not None and all(p is not None for p in self.ends)
        self.run_btn.config(state="normal" if ok else "disabled")
        available = ready and bool(self.tracks)
        visible = any(v.get() for v in self.show_route.values())
        self.export_btn.config(state="normal" if available else "disabled")
        state = "normal" if available and visible else "disabled"
        for control in (self.play_btn, self.scrub, self.rewind_btn):
            control.config(state=state)
        if self.started is not None and state == "disabled":
            self.pause_play()
        if self.grid is None:
            if self.server:
                self.grid_info.config(text="兩趟完成後，先按「結束接收」")
            elif missing:
                self.grid_info.config(text=f"{missing}的接觸資料不足")
            else:
                self.grid_info.config(text="尚未建立網格")

    def submit(self, task, done, msg):
        self.note(msg)
        self.job = self.pool.submit(task)
        self.buttons()
        def check():
            if self.job is not future:
                return
            if not future.done():
                self.root.after(60, check)
                return
            self.job = None
            try:
                done(future.result())
            except Exception as exc:
                self.note(str(exc), True)
            self.buttons()
        future = self.job
        self.root.after(60, check)

    def build(self):
        try:
            step, radius, margin, gap = self.params()
        except ValueError as err:
            self.note(str(err), True)
            return
        self.update_passes()
        self.grid, self.paths = None, {}
        self.refresh()
        passes, use_wall = self.passes, self.source.get() == "wall"
        def done(grid):
            self.grid = grid
            for i, p in enumerate(self.ends):
                rc = None if p is None else grid.cell(p)
                self.ends[i] = grid.center(rc) if rc is not None else None
            self.pick = next((i for i, p in enumerate(self.ends) if p is None), None)
            self.refresh()
            self.note("白色區域可選點，虛線是兩端的封口。請檢查輪廓後選取起點和終點。"
                      if self.pick is not None else "網格已更新。確認端點後，按「計算兩種 A*」。")
        self.submit(lambda: build_grid(passes, use_wall, step, radius, margin, gap),
                    done, "正在建立可通行網格…")

    def plan(self):
        grid = self.grid
        a, b = [grid.cell(p) for p in self.ends]
        self.paths = {}
        self.refresh(keep_view=True)
        def done(result):
            self.paths = result
            self.refresh(keep_view=True)
            self.note(self.track_error or "兩條軌跡共用同一速度。可預覽、拖曳時間軸或匯出兩份 XY 軌跡 CSV。",
                      bool(self.track_error))
        self.submit(lambda: {key: astar(grid, a, b, key) for key in ROUTES},
                    done, "正在計算 A*，請稍候…")

    def select(self, i):
        self.pick = i
        self.buttons()
        self.note("請在白色通道內點選" + ("起點 S" if i == 0 else "終點 G") + "。")

    # ---------- 排除量測點 ----------

    def cancel_edit(self):
        if self.editing:
            if self.drag and self.drag[2] in self.ax.patches:
                self.drag[2].remove()
            self.editing, self.drag = False, None
            self.samples.set(self.previous_samples)
            self.draw_points()
            self.buttons()
            self.note("已取消選取。")

    def toggle_edit(self):
        if self.editing:
            self.cancel_edit()
            return
        try:
            self.params()
        except ValueError as err:
            self.note(str(err), True)
            return
        if self.toolbar.mode:
            self.note("請先關閉圖下方的平移或放大鏡，再選取異常點。", True)
            return
        self.editing = True
        self.previous_samples = self.samples.get()
        self.samples.set("只顯示建圖來源")
        self.draw_points()
        self.buttons()
        scope = "只移除紅點，保留 TCP" if self.source.get() == "wall" else "移除 TCP 及對應的紅點"
        self.note(f"點一下選單點，或按住左鍵框選。{scope}。按 Esc 取消。")

    def drag_move(self, event):
        if self.drag and event.inaxes == self.ax:
            x, y, rect = self.drag
            rect.set_bounds(x, y, event.xdata-x, event.ydata-y)
            self.canvas.draw_idle()

    def drag_end(self, event):
        if not self.drag:
            return
        x, y, rect = self.drag
        self.drag = None
        if rect in self.ax.patches:
            rect.remove()
        self.canvas.draw_idle()
        if event.inaxes != self.ax or self.toolbar.mode:
            self.cancel_edit()
            return
        kind = self.source.get()
        wall = kind == "wall"
        points = np.vstack([p[int(wall)] for p in self.passes])
        ids = np.concatenate([idx[hit] if wall else idx
                              for idx, (_, _, hit) in zip(self.row_ids, self.passes)])
        a, b = np.array([x, y]), np.array([event.xdata, event.ydata])
        # 以畫面像素做單點選取，放大後也能精準點選。
        to_screen = self.ax.transData.transform
        if np.linalg.norm(to_screen(a)-to_screen(b)) < 5:
            distances = np.linalg.norm(to_screen(points)-to_screen(b), axis=1)
            nearest = distances.argmin()
            selected = ids[[nearest]] if distances[nearest] <= 9 else ids[:0]
        else:
            inside = (points >= np.minimum(a, b)) & (points <= np.maximum(a, b))
            selected = ids[inside.all(axis=1)]
        if not len(selected):
            self.note("沒有選到量測點，請重新點選或框選，按 Esc 取消。")
            return
        what = "個紅點，保留原 TCP" if wall else "筆 TCP 及對應的紅點"
        if not messagebox.askokcancel("手動排除", f"排除 {len(selected):,} {what}？\n原始 CSV 會保留，網格及舊路徑會清除。"):
            self.cancel_edit()
            return
        self.edits.append((kind, selected))
        self.editing = False
        self.samples.set(self.previous_samples)
        self.show_removed["manual"].set(True)
        self.apply_edits(f"已排除 {len(selected):,} {what}。")

    def undo_edit(self):
        try:
            self.params()
        except ValueError as err:
            self.note(str(err), True)
            return
        if self.edits:
            _, selected = self.edits.pop()
            self.apply_edits(f"已復原上一次排除的 {len(selected):,} 筆。")

    def apply_edits(self, msg):
        self.grid, self.paths = None, {}
        self.update_passes()
        self.refresh(keep_view=True)
        self.note(msg + "請重新建立網格。")

    def click(self, event):
        if self.editing:
            if event.button == 3:
                self.cancel_edit()
            elif event.button == 1 and event.inaxes == self.ax and not self.toolbar.mode:
                rect = Rectangle((event.xdata, event.ydata), 0, 0, edgecolor=ACCENT,
                                 facecolor="#006e7026", lw=1.4, zorder=10)
                self.ax.add_artist(rect)
                self.drag = (event.xdata, event.ydata, rect)
            return
        if (not self.grid or self.job or event.inaxes != self.ax or self.toolbar.mode
                or event.button not in (1, 3)):
            return
        i = 1 if event.button == 3 else self.pick
        if i is None:
            self.note("請按「起點」或「終點」重新選取要移動的標記。")
            return
        rc = self.grid.cell((event.xdata, event.ydata))
        if rc is None:
            self.note("這一格無法通行，請點選白色區域。", True)
            return
        other = self.ends[1-i]
        if other is not None and self.grid.cell(other) == rc:
            self.note("起點與終點不能在同一格。", True)
            return
        self.ends[i] = self.grid.center(rc)
        self.paths = {}
        self.pick = 1-i if other is None else None
        self.refresh(keep_view=True)
        if self.pick is None:
            self.note("起終點已就位，請按「計算兩種 A*」。")
        else:
            self.select(self.pick)

    # ---------- 等速取樣與預覽 ----------

    def update_tracks(self):
        self.pause_play()
        self.track_source = self.paths
        self.tracks = {}
        self.track_error = ""
        self.duration = 0.
        self.play_time.set(0.)
        self.clock_label.config(text="0.00 s")
        self.step_info.config(text="—")
        try:
            try:
                hz, speed = float(self.hz.get()), float(self.speed.get())
            except ValueError:
                raise ValueError("請填寫更新頻率（Hz）與速度（mm/s）。") from None
            spacing = sample_spacing(hz, speed)
            self.step_info.config(text=f"{spacing:.5g} mm / 列")
            tracks = {}
            for key, nodes in self.paths.items():
                xy = self.grid.center(nodes)
                # 螢幕播放與寫檔使用完全相同的座標精度。
                points = np.round(interpolate_route(xy, hz, speed), 6)
                check_track(self.grid, points)
                tracks[key] = points
            self.tracks = tracks
            self.track_hz, self.track_speed = hz, speed
            if tracks:
                self.duration = (max(map(len, tracks.values())) - 1) / hz
        except ValueError as err:
            self.track_error = str(err)
        self.scrub.configure(to=self.duration or 1)
        for key, (name, _, _) in ROUTES.items():
            value = "—"
            if key in self.tracks:
                count = len(self.tracks[key])
                value = f"{(count-1)/self.track_hz:.2f} s · {count:,} 列"
            self.timing[key].config(text=f"{name} {value}")

    def motion_changed(self, *_):
        self.update_tracks()
        self.buttons()
        self.paint_frame()
        if self.track_error:
            self.note(self.track_error, True)
        elif self.tracks:
            self.note("已依共用速度重新取樣。可預覽或拖曳時間軸，匯出時會儲存兩條路線。")
        elif not self.server:
            self.note("請先完成 A* 路徑規劃。")

    def pause_play(self):
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        self.started = None
        self.play_btn.config(text="預覽")

    def rewind(self):
        self.pause_play()
        self.seek(0)

    def toggle_play(self):
        if self.started is not None:
            self.pause_play()
            self.play_btn.config(text="繼續")
            return
        if not self.tracks:
            return
        if self.play_time.get() >= self.duration:
            self.play_time.set(0.)
        self.started = time.monotonic() - self.play_time.get()
        self.play_btn.config(text="暫停")
        self.tick()

    def tick(self):
        # 畫面更新率與 LabVIEW 取樣率分開，繪圖較慢時仍以實際經過時間定位。
        self.play_job = None
        if self.started is None:
            return
        now = min(self.duration, time.monotonic() - self.started)
        self.play_time.set(now)
        self.paint_frame()
        if now >= self.duration:
            self.pause_play()
            self.play_btn.config(text="重播")
        else:
            self.play_job = self.root.after(30, self.tick)

    def seek(self, value):
        t = max(0., min(float(value), self.duration))
        self.play_time.set(t)
        if self.started is not None:
            self.started = time.monotonic() - t
        else:
            self.play_btn.config(text="預覽" if t == 0 else ("重播" if t >= self.duration else "繼續"))
        self.paint_frame()

    def cache_plot(self, event):
        # 地圖可含數萬個點。縮放或重畫才更新背景，平時只移動兩個標記。
        self.background = self.canvas.copy_from_bbox(self.ax.bbox) if self.tracks else None
        self.draw_markers()

    def draw_markers(self):
        t = self.play_time.get()
        if t <= 0 and self.started is None:
            return
        for key, points in self.tracks.items():
            if not self.show_route[key].get():
                continue
            index = min(int(t * self.track_hz + 1e-9), len(points)-1)
            x, y = points[index]
            marker = self.markers[key]
            marker.set_data([x], [y])
            self.ax.draw_artist(marker)

    def paint_frame(self):
        self.clock_label.config(text=f"{self.play_time.get():.2f} s")
        if self.background is None:
            self.canvas.draw_idle()
        else:
            self.canvas.restore_region(self.background)
            self.draw_markers()
            self.canvas.blit(self.ax.bbox)

    # ---------- 繪圖與選點 ----------

    def refresh(self, keep_view=False):
        self.background = None
        if self.track_source is not self.paths:
            self.update_tracks()
        ax, grid = self.ax, self.grid
        bounds = ax.get_xlim(), ax.get_ylim()
        ax.clear()
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)")
        ax.tick_params(labelsize=9, colors=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
        for border in ax.spines.values():
            border.set_color("#b8cad4")
        if grid:
            x0, y0 = grid.origin
            h, w = grid.free.shape
            ax.imshow(grid.free, cmap=ListedColormap(["#dce6ec", PAPER]), vmin=0, vmax=1,
                      extent=(x0, x0+w*grid.step, y0, y0+h*grid.step),
                      interpolation="nearest", origin="lower", zorder=0)
            for gate in grid.gates:
                ax.plot(*gate.T, "--", color="#466274", lw=1.4)
        else:
            ax.grid(color="#e0e9ee", linewidth=.7)
        self.lattice = LineCollection([], colors="#8da7b9", linewidths=.43, alpha=.40, zorder=1)
        ax.add_collection(self.lattice, autolim=False)
        if not any(len(p[0]) for p in self.passes) and not any(
                len(v) and self.show_removed[k].get() for k, v in self.removed.items()):
            msg = "Waiting for XY data" if self.server else "No contact data"
            ax.text(.5, .53, msg, transform=ax.transAxes, fontsize=17,
                    color=MUTED, ha="center", va="center", gid="waiting")
            ax.text(.5, .45, f"{self.host}   /   TCP {self.port}", transform=ax.transAxes,
                    fontsize=11, color=MUTED, ha="center", gid="waiting")
        self.dots = []
        for color in (LEFT, RIGHT, WALL):
            dot, = ax.plot([], [], ".", color=color, ms=4 if color == WALL else 3,
                           linestyle="none", zorder=3 if color == WALL else 2)
            self.dots.append(dot)
        self.crosses = {}
        for key, (_, color) in REMOVED.items():
            marker, = ax.plot([], [], "x", ms=5, mew=1.1, color=color, zorder=4)
            self.crosses[key] = marker
        self.draw_points()
        self.markers = {}
        for key, (_, color, style) in ROUTES.items():
            length_text, gap_text = self.metrics[key]
            length_text.config(text="—")
            gap_text.config(text="—")
            if key not in self.paths:
                continue
            route = self.paths[key]
            xy = grid.center(route)
            length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
            closest = grid.clearance[tuple(route.T)].min()
            length_text.config(text=f"{length:.2f}")
            gap_text.config(text=f"{closest:.2f}")
            if self.show_route[key].get():
                ax.plot(*xy.T, color=color, linestyle=style, lw=2.5, zorder=5)
            # 同一位置時，橘色菱形仍能在紫色圓點上辨認。
            self.markers[key], = ax.plot([], [], marker="o" if key else "D", ls="none",
                                          ms=14 if key else 7, mfc=color, mec=PAPER,
                                          mew=1.5, animated=True, zorder=8)
        for point, title, color in zip(self.ends, ("S","G"), ("#124e6c", "#95205c")):
            if grid and point is not None:
                ax.annotate(title, point, ha="center", va="center", fontsize=10, weight="bold",
                            color=PAPER, bbox=dict(boxstyle="circle,pad=.3", fc=color, ec=PAPER),
                            zorder=6)
        if keep_view:
            ax.set_xlim(bounds[0])
            ax.set_ylim(bounds[1])
        else:
            self.toolbar.update()
        ax.callbacks.connect("xlim_changed", lambda _: self.mesh())
        ax.callbacks.connect("ylim_changed", lambda _: self.mesh())
        self.mesh()
        self.buttons()
        self.canvas.draw_idle()

    def draw_points(self):
        if any(len(p[0]) for p in self.passes):
            for text in list(self.ax.texts):
                if text.get_gid() == "waiting":
                    text.remove()
        l, r = self.passes
        mode = self.samples.get()
        for obj, pts in zip(self.dots, (l[0], r[0], np.vstack((l[1], r[1])))):
            stride = max(1, math.ceil(len(pts)/50000)) if self.server else 1
            obj.set_data(*pts[::stride].T)
            selected = (obj is self.dots[2]) == (self.source.get() == "wall")
            obj.set_visible(mode == "全部量測點" or (mode == "只顯示建圖來源" and selected))
        for key, obj in self.crosses.items():
            obj.set_data(*self.removed[key].T)
            obj.set_visible(self.show_removed[key].get())
        self.ax.relim(visible_only=True)
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    def mesh(self):
        """格子小於螢幕像素時只稀疏顯示格線。計算仍使用原格距。"""
        if not self.grid:
            return
        grid = self.grid
        h, w = grid.free.shape
        x0, y0 = grid.origin
        x1, y1 = grid.origin + np.array([w,h])*grid.step
        xmin, xmax = self.ax.get_xlim()
        ymin, ymax = self.ax.get_ylim()
        pixel = max((xmax-xmin)/max(1,self.ax.bbox.width), (ymax-ymin)/max(1,self.ax.bbox.height))
        n = max(1, math.ceil(5 * pixel / grid.step))
        lines = []
        if self.lines.get():
            for i in range(0,w+1,n):
                x = x0 + i*grid.step
                if xmin <= x <= xmax:
                    lines.append([(x,y0),(x,y1)])
            for j in range(0,h+1,n):
                y = y0 + j*grid.step
                if ymin <= y <= ymax:
                    lines.append([(x0,y),(x1,y)])
        self.lattice.set_segments(lines)
        detail = f"每 {n} 格一線" if self.lines.get() else "格線已隱藏"
        self.grid_info.config(text=f"{w} × {h} 格   ·   {detail}")
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes != self.ax or self.drag:
            return
        scale = .75 if event.step > 0 else 1/.75
        self.toolbar.push_current()
        for f, limits, center in [(self.ax.set_xlim, self.ax.get_xlim(), event.xdata),
                                  (self.ax.set_ylim, self.ax.get_ylim(), event.ydata)]:
            f(center + (np.asarray(limits) - center)*scale)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    # ---------- TCP 連線及 CSV ----------

    def reset(self):
        self.cancel_edit()
        self.edits.clear()
        self.show_removed["origin"].set(False)
        self.samples.set("全部量測點")
        if self.job:
            self.job.cancel()
            self.job = None
        self.rows, self.bad, self.drawn = [], 0, None
        self.grid, self.paths, self.ends, self.pick = None, {}, [None, None], 0
        self.update_passes()
        self.refresh()

    def listen(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.bind((self.host, self.port))
            server.listen(1)
            server.setblocking(False)
        except OSError as err:
            server.close()
            self.connection.config(text="●  離線")
            self.refresh()
            self.note(f"無法監聽 {self.host}:{self.port}，請確認網卡或先關閉 receive_xy.py。{err}", True)
            return
        self.server, self.log_path = server, None
        self.listen_btn.config(text="結束接收")
        self.connection.config(text=f"●  等待連線    {self.host}:{self.port}")
        self.reset()
        self.note("原始資料自動寫入 maze_logs。接收左右兩趟後按「結束接收」，程式會自動修整入口和出口。")

    def disconnect(self):
        if self.conn:
            self.conn.close()
            self.conn = None
        self.connection.config(text=f"●  等待連線    {self.host}:{self.port}")

    def stop(self):
        if self.server:
            self.disconnect()
            self.server.close()
            self.server = None
        if self.log:
            self.log.close()
            self.log = None
        self.listen_btn.config(text="開始接收")
        self.connection.config(text="●  離線")

    def toggle(self):
        try:
            self.params()
        except ValueError as err:
            self.note(str(err), True)
            return
        if self.server:
            if self.conn and not messagebox.askokcancel("結束接收", "LabVIEW 仍在線。現在關閉連線可能漏掉末筆資料，確定結束？"):
                return
            self.stop()
            self.update_passes()
            self.refresh()
            if self.log_path:
                self.connection.config(text="●  已儲存   " + self.log_path.name)
            missing = self.missing_sides()
            if missing:
                self.note(f"{missing}的接觸資料不足，無法建立網格。請確認 Contact 訊號並完成左右兩趟量測。", True)
            else:
                self.note("已依左右兩趟的首次及末次接觸修整軌跡。請按「建立 / 更新網格」。")
        else:
            self.listen()

    def receive(self):
        if not self.conn:
            try:
                self.conn, addr = self.server.accept()
            except BlockingIOError:
                return
            self.conn.setblocking(False)
            self.buffer = b""
            self.connection.config(text=f"●  接收中    {addr[0]}")
        try:
            data = self.conn.recv(65536)
        except BlockingIOError:
            return
        except ConnectionError:
            data = b""
        if not data:
            if self.buffer.strip():
                self.bad += 1
            self.disconnect()
            self.note("連線已關閉，可接續下一趟。完成兩趟後按「結束接收」。")
            return
        parts = (self.buffer + data).split(b"\n")
        self.buffer = parts.pop()
        if len(self.buffer) > 4096:
            self.buffer = b""
            self.bad += 1
            self.note("未收到換行，請檢查 LabVIEW 每筆結尾的 LF。", True)
        new_rows = []
        for line in parts:
            if not line.strip():
                continue
            try:
                new_rows.append(parse_row(line.split(b",")))
            except ValueError:
                self.bad += 1
                self.note("部分樣本無效，請確認 ID, Time, X, Y, Contact, Side, Nx, Ny。", True)
        if new_rows:
            if not self.log:
                LOG_DIR.mkdir(exist_ok=True)
                self.log_path = LOG_DIR / datetime.now().strftime("maze_%Y%m%d_%H%M%S_%f.csv")
                self.log = self.log_path.open("x", newline="", encoding="utf8")
                self.writer = csv.writer(self.log)
                self.writer.writerow(HEADER)
            self.writer.writerows(new_rows)
            self.log.flush()
            self.rows.extend(new_rows)

    def poll(self):
        if self.server:
            try:
                self.receive()
                state = (len(self.rows), self.bad)
                if state != self.drawn and time.monotonic()-self.last_draw >= .15:
                    self.update_passes()
                    self.draw_points()
                    self.drawn = state
                    self.last_draw = time.monotonic()
            except OSError as err:
                self.stop()
                try:
                    self.update_passes()
                except ValueError:
                    pass  # 參數尚未填完整，修正後由 changed() 自動更新。
                self.refresh()
                self.note(f"接收或寫檔失敗：{err}", True)
            except ValueError as err:
                self.note(str(err), True)
        self.root.after(40, self.poll)

    def export(self):
        if not self.tracks:
            return
        self.pause_play()
        folder = filedialog.askdirectory(title="選擇兩份等速 XY 軌跡的儲存資料夾")
        if not folder:
            return
        try:
            files = save_routes(folder, self.tracks)
            if files is None:
                return
            self.note(f"已儲存 {files[True].name} 和 {files[False].name}。每列 X,Y（mm），無標題列。")
        except (OSError, ValueError) as err:
            self.note(str(err), True)

    def close(self):
        self.pause_play()
        self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Planner(window)
    window.mainloop()
