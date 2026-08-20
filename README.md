# On-Demand YOLO Detection Service (ROS 2)

A ROS 2 C++ node that runs YOLOv8 object detection on one image only when its
service is called. It publishes the resulting bounding boxes as
`vision_msgs/msg/Detection2DArray`.

The original assignment brief is preserved in [ASSIGNMENT.md](ASSIGNMENT.md).

## Interface

| Item | Value |
| --- | --- |
| Node | `yolo_service_node` |
| Trigger service | `/yolo_detector/trigger_inference` (`std_srvs/srv/Trigger`) |
| Detection topic | `/yolo/detections` (`vision_msgs/msg/Detection2DArray`) |
| Input image parameter | `image_path` |

The node has no image subscription and no inference timer. It loads the model at
startup, then remains idle until `/yolo_detector/trigger_inference` is called.

## Design choices

- **C++ and ONNX Runtime:** C++ avoids Python overhead and ONNX Runtime supports
  a portable CPU fallback. On Apple Silicon it can optionally use CoreML.
- **YOLOv8n:** The supplied `yolov8n.pt` is exported as a static 640×640 ONNX
  model (`models/yolov8n.onnx`). It is small enough for low-latency inference.
- **Letterboxing and NMS:** Images preserve their aspect ratio before inference;
  detected boxes are then mapped back to original-image coordinates and filtered
  with non-maximum suppression.
- **Configurable filtering:** Confidence, IoU, object classes, and an optional
  colour filter are ROS parameters.

## Setup

Install ROS dependencies:

```bash
sudo apt update
sudo apt install ros-$ROS_DISTRO-vision-msgs ros-$ROS_DISTRO-cv-bridge libopencv-dev
```

Install a matching ONNX Runtime release and set `ONNXRUNTIME_ROOT` to its install
directory (the directory containing `include/` and `lib/`). For example, for the
official Linux x64 CPU release:

```bash
curl -L -o onnxruntime.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.29.0/onnxruntime-linux-x64-1.29.0.tgz
mkdir -p ~/.local/opt
tar xzf onnxruntime.tgz -C ~/.local/opt
export ONNXRUNTIME_ROOT=$HOME/.local/opt/onnxruntime-linux-x64-1.29.0
```

Build in a ROS 2 workspace:

```bash
cd ~/ros2_ws
colcon build --packages-select perception_assignment \
  --cmake-args -DONNXRUNTIME_ROOT=$ONNXRUNTIME_ROOT -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

`CMakeLists.txt` also searches standard system locations, so
`ONNXRUNTIME_ROOT` is unnecessary for a system-wide installation.

## Run

Start the node, optionally choosing an image:

```bash
ros2 run perception_assignment yolo_service_node --ros-args \
  -p image_path:="data/image_1.jpg"
```

In another terminal, request exactly one inference:

```bash
ros2 service call /yolo_detector/trigger_inference std_srvs/srv/Trigger "{}"
```

Inspect the published detections:

```bash
ros2 topic echo /yolo/detections
```

Run the included RViz demo:

```bash
ros2 launch perception_assignment demo.launch.py
```

Use `rviz:=false` on a headless machine.

## Parameters

| Parameter | Default | Purpose |
| --- | --- | --- |
| `image_path` | package sample image | Image read when the service is called. |
| `model_path` | package ONNX model | YOLOv8 ONNX model. |
| `conf_thres` | `0.5` | Minimum detection confidence. |
| `iou_thres` | `0.45` | IoU threshold for non-maximum suppression. |
| `target_classes` | `[]` | Object class names to retain; empty keeps all. |
| `target_color` | `""` | Optional colour filter: `red`, `orange`, `yellow`, `green`, `blue`, or `purple`. |
| `color_ratio` | `0.25` | Fraction of a box that must match the colour filter. |
| `use_coreml` | `true` | Use CoreML when the installed runtime supports it. |
| `coreml_compute_units` | `CPUAndGPU` | CoreML compute-unit preference. |
| `intra_op_threads` | `0` | CPU inference threads; `0` uses ONNX Runtime's default. |
| `warmup` | `false` | Optional startup inference; disabled to preserve strict trigger-only behaviour. |
| `frame_id` | `camera` | Frame ID on published detection messages. |

For example, detect only bowls and cups:

```bash
ros2 run perception_assignment yolo_service_node --ros-args \
  -p target_classes:="['bowl','cup']"
```

## Performance

Measured on an Apple M4 Pro running ROS 2 Jazzy and ONNX Runtime 1.29:

| Configuration | Mean inference | Mean end-to-end pipeline |
| --- | ---: | ---: |
| CoreML (`CPUAndGPU`), triggered at 8 Hz | 14.1 ms | 15.8 ms |
| ONNX Runtime CPU provider | 23.4 ms | 24.4 ms |

The first CoreML inference can take longer because the provider completes lazy
initialisation. Use `warmup:=true` only when that trade-off is acceptable.

## Optional model export

The included ONNX model was created from the supplied checkpoint. To recreate it:

```bash
pip install ultralytics onnx onnxslim
python tools/export_onnx.py --weights models/yolov8n.pt
```

## Package layout

```text
src/yolo_service_node.cpp   ROS 2 service and message publisher
src/yolo_detector.*         ONNX Runtime, preprocessing, decoding, and filtering
CMakeLists.txt              C++ build and installation rules
models/yolov8n.onnx         Runtime model
tools/export_onnx.py        Optional model-export helper
perception_assignment/      Provided image publisher and RViz visualizer
```
