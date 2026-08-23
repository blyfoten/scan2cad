import sys
sys.path.insert(0, ".")
import cv2
from scan2cad.pipeline import FloorPlanReconstructor

rec = FloorPlanReconstructor(use_ai=False)

samples = [
    "villa-sandstrom-planritning.width-1000.jpg",
    "IMG_6131.png",
    "Typritning_A-40-1-100.jpg",
    "Typritning_A-40-1-110.jpg",
]

for name in samples:
    path = f"examples/input/{name}"
    img = cv2.imread(path)
    fp, debug = rec.reconstruct(img)
    print(f"=== {name} ===")
    print(f"  Walls: {len(fp.walls)} | Rooms: {len(fp.rooms)} | Openings: {len(fp.openings)}")
    if fp.rooms:
        room_summaries = [f"{r.name} ({r.area:.1f} m2)" for r in fp.rooms[:6]]
        print(f"  Sample Rooms: {room_summaries}")
    print()
