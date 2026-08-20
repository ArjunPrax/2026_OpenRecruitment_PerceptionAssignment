#!/usr/bin/env python3
"""Export the PyTorch YOLOv8 checkpoint to the ONNX graph the C++ node loads.

The node expects a static 1x3x640x640 float input and reads the class names
from the `names` entry Ultralytics writes into the ONNX metadata, so keep
`dynamic=False` and leave the metadata untouched.

    pip install ultralytics onnx onnxslim
    python tools/export_onnx.py --weights models/yolov8n.pt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default='models/yolov8n.pt')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    exported = YOLO(args.weights).export(
        format='onnx',
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
    )
    print(f'Wrote {Path(exported).resolve()}')


if __name__ == '__main__':
    main()
