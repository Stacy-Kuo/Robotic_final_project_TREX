# Robotic_final_project_TREX

Vision-free, force-guided tactile exploration and offline A* path planning for a desktop dental probing benchmark. A six-axis robotic arm explores an unknown 3D-printed irregular cavity maze using wrist force/torque (F/T) feedback without visual markers or a prior map, streams tactile samples over TCP to a Python GUI (`maze_planner.py`), reconstructs a 2D occupancy and clearance grid, and exports constant-speed reference trajectories (`conservative.csv` and `aggressive.csv`) for compliant replay.

## System Overview

The full experimental workflow separates real-time robot control (run externally in LabVIEW) from offline mapping and path planning (included in this repository):

1. **Hardware Setup:** Mecademic Meca500 six-axis robotic arm, ATI Mini40 six-axis F/T sensor, custom clamp, contra-angle dental handpiece, and a slender probe tip (`0.5 mm` radius).
2. **Calibration (Two-Phase):**
   - *Phase I:* F/T sensor bias and gravity compensation to isolate external contact forces in the robot base frame.
   - *Phase II:* Four-point tool center point (TCP) calibration with least-squares estimation and residual checking relative to the A6 flange.
3. **Blind Wall-Following Exploration (LabVIEW, 1000 Hz):** Admittance-controlled left-wall (`side = 1`) and right-wall (`side = -1`) passes stream synchronized 8-column tactile packets over TCP.
4. **Mapping & Dual-Mode A\* Planning (Python):** `maze_planner.py` logs raw packets, filters outliers, corrects reversed contact normals, builds a masked clearance grid, plans both conservative and aggressive A* paths, and resamples them for trajectory replay.
5. **Compliant Trajectory Tracking (LabVIEW, 100 Hz):** Replays the exported CSV waypoints using position-guided admittance control (default nominal speed: `5 mm/s`).

> Note: This repository hosts the 3D-printed maze CAD file and the read-only Python TCP receiver/planner. The LabVIEW VIs and robot control scripts are not included here; `maze_planner.py` only reads streamed data and does not send commands to the robot.

## Repository Structure

```text
Robotic_final_project_TREX/
├── Maze100_Flat_Rerouted_v6_H15.stl   # 3D-printed PLA maze model (100 × 100 × 15 mm)
├── maze_planner.py                    # Live TCP receiver, preprocessing, GUI, and offline A* planner
└── README.md
```

## 3D-Printed Maze Testbed

`Maze100_Flat_Rerouted_v6_H15.stl` defines a `100 × 100 × 15 mm` PLA testbed that emulates an irregular dental caries cavity rather than a standard orthogonal grid maze:

- **Geometry:** Recessed vertical channel walls over a solid flat bottom plate for constant-height 2D exploration, with open entry and exit slots for horizontal probe access.
- **Irregular features:** Curved walls and rounded lobes, narrow channels with tight U-turns, sharp tapered ridges, and asymmetric variable-width passages.
- **Modeling simplifications:** A 3D cavity is simplified to 2.5D vertical walls at constant height, and heterogeneous tooth tissue is simplified to homogeneous rigid PLA with no visual markers.

## Requirements

- Python 3 (with `tkinter` enabled; on some Linux distributions install `python3-tk` separately)
- Python packages:

```bash
pip install numpy scipy pillow matplotlib
```

## Usage

### 1. Configure Network Endpoint (if needed)

`maze_planner.py` acts as a TCP server and automatically starts listening on startup using the defaults near the top of the file:

```python
HOST, PORT = "192.168.10.224", 5005
PROBE_RADIUS_MM = 0.5
NORMAL_SIGN = 1  # +1 points toward the wall, -1 points toward the probe
```

Update `HOST` and `PORT` to match your local network interface before launching if your LabVIEW sender connects to a different address.

### 2. Launch the Planner GUI

```bash
python maze_planner.py
```

Raw incoming streams are automatically written to `maze_logs/maze_YYYYMMDD_HHMMSS_ffffff.csv`.

> Note: `maze_planner.py` accepts live TCP streams from LabVIEW and does not include a standalone CSV file-import dialog.

### 3. Workflow in the GUI

1. **Stream Dual-Wall Passes:** Run both the left-wall (`side = 1`) and right-wall (`side = -1`) passes from LabVIEW. Click **結束接收** once both passes finish to close the socket and automatically trim pre-contact entry and post-contact exit segments.
2. **Build Grid (`01 建立網格`):** Select the mapping boundary source (**藍綠 TCP** or **紅色接觸點**), adjust parameters if needed, and click **建立 / 更新網格**. You can toggle excluded point layers (`原點`, `入口`, `出口`, `手動`), delete outlier points/regions (**刪除 TCP** / **刪除紅點** with **復原**; original raw CSV files remain untouched), or toggle **修正反向紅點** / **整體反轉**.
3. **Select Endpoints (`02 在圖上選點`):** Click inside the white navigable region to place Start (**S 起點**, left-click) and Goal (**G 終點**, right-click).
4. **Plan & Compare (`03 比較 A* 路徑`):** Click **計算兩種 A\*** to compute both **保守 (Conservative)** and **激進 (Aggressive)** paths and inspect route length (mm) and minimum clearance (mm).
5. **Resample, Preview & Export:** Set **更新頻率** (default `100 Hz`) and **共用速度** (default `5 mm/s`), preview synchronized motion along the timeline (**預覽** / **回起點**), and click **產生兩份軌跡 CSV** to save `conservative.csv` and `aggressive.csv`.

### Default Parameters

| Parameter (GUI Label) | Default | Description |
| :--- | :--- | :--- |
| Mapping source | `tcp` | Boundary source: probe-center TCP (`tcp`) or offset wall points (`wall`) |
| Cell size (`每格大小`) | `0.25 mm` | 2D occupancy grid resolution |
| Probe radius (`探針半徑`) | `0.50 mm` | Used for wall-point offset and clearance adjustment |
| Extra margin (`額外留距`) | `0.25 mm` | Additional clearance threshold beyond cell half-diagonal |
| Max gap (`最大補點缺口`) | `5.00 mm` | Maximum allowed jump between consecutive boundary samples |
| Correct reversed normals (`修正反向紅點`) | Enabled | Flips wall normals pointing to the opposite side along stable segments |
| Global flip (`整體反轉`) | Disabled | Globally negates `NORMAL_SIGN` (`+1` ↔ `-1`) |
| Update rate (`更新頻率`) | `100 Hz` | Resampling frequency for exported trajectories |
| Shared speed (`共用速度`) | `5 mm/s` | Constant feed speed (`0.05 mm` per row at `100 Hz`) |

Internal limits are capped at `MAX_CELLS = 1,500,000` grid cells and `MAX_SAMPLES = 1,000,000` rows per exported trajectory.

## Data Interfaces

### Input: LabVIEW TCP Stream (LF-Terminated CSV)

Each line must contain 8 comma-separated numeric fields matching the header saved to `maze_logs/`:

```text
id,t_s,x_mm,y_mm,contact,side,nx,ny
```

| Field | Validation / Meaning |
| :--- | :--- |
| `id` | Sample identifier (finite float; need not be unique) |
| `t_s` | Timestamp in seconds (finite float) |
| `x_mm`, `y_mm` | Probe TCP coordinates in millimeters (finite floats) |
| `contact` | `1` for wall contact, `0` for no contact |
| `side` | `1` for left-wall pass, `-1` for right-wall pass |
| `nx`, `ny` | Planar normal vector components (invalid/zero normals still keep the TCP position) |

### Output: Exported Trajectory CSVs

Exporting writes two headerless ASCII CSV files containing `X,Y` waypoints in millimeters (rounded up to 6
