#ifndef PERCEPTION_ASSIGNMENT__YOLO_DETECTOR_HPP_
#define PERCEPTION_ASSIGNMENT__YOLO_DETECTOR_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

namespace perception_assignment
{

/// A single detection, expressed in the coordinate frame of the original image.
struct Detection
{
  cv::Rect2f box;
  float score{0.0f};
  int class_id{-1};
  std::string class_name;
};

/// Wall-clock cost of each stage of a single `detect()` call.
struct StageTimings
{
  double preprocess_ms{0.0};
  double inference_ms{0.0};
  double postprocess_ms{0.0};

  double total_ms() const {return preprocess_ms + inference_ms + postprocess_ms;}
};

struct DetectorOptions
{
  std::string model_path;
  float conf_threshold{0.5f};
  float iou_threshold{0.45f};
  /// Class names to keep. Empty keeps every class.
  std::vector<std::string> target_classes;
  /// Optional colour gate applied to surviving boxes. Empty disables it.
  std::string target_color;
  /// Minimum fraction of ROI pixels matching `target_color` for a box to survive.
  float color_ratio{0.25f};
  bool use_coreml{true};
  /// CoreML compute units: ALL, CPUAndGPU, CPUAndNeuralEngine or CPUOnly.
  std::string coreml_compute_units{"CPUAndGPU"};
  /// 0 lets ONNX Runtime pick the thread count.
  int intra_op_threads{0};
};

/// ONNX Runtime YOLOv8 detector.
///
/// The class owns every buffer it needs, so a steady-state `detect()` call
/// performs no heap allocation. It has no ROS dependency, which keeps the
/// inference path testable on its own.
class YoloDetector
{
public:
  explicit YoloDetector(const DetectorOptions & options);

  /// Runs the full pipeline on a BGR image and reports per-stage timings.
  std::vector<Detection> detect(const cv::Mat & bgr, StageTimings & timings);

  /// Executes one inference on a blank tensor to pay lazy backend costs up front.
  void warmup();

  /// Execution provider actually in use, e.g. "CoreML (MLProgram)" or "CPU".
  const std::string & backend() const {return backend_;}
  cv::Size input_size() const {return cv::Size(net_w_, net_h_);}
  size_t num_classes() const {return class_names_.size();}
  /// Class ids retained by the filter, or empty when every class is kept.
  const std::vector<int> & active_classes() const {return active_classes_;}

private:
  void build_session();
  void query_io_layout();
  void load_class_names();
  void resolve_active_classes();
  void preprocess(const cv::Mat & bgr);
  void decode(std::vector<Detection> & out);
  bool color_matches(const cv::Mat & bgr, const cv::Rect & roi) const;

  DetectorOptions options_;
  std::string backend_{"CPU"};

  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "yolo_service_node"};
  Ort::SessionOptions session_options_;
  Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU)};
  std::unique_ptr<Ort::Session> session_;

  std::string input_name_;
  std::string output_name_;
  const char * input_name_ptr_{nullptr};
  const char * output_name_ptr_{nullptr};

  int net_w_{640};
  int net_h_{640};
  int64_t num_anchors_{0};
  int64_t num_attrs_{0};
  /// Element step between consecutive anchors / attributes in the output tensor.
  int64_t anchor_step_{1};
  int64_t attr_step_{0};
  bool static_output_{false};

  std::vector<float> input_buffer_;
  std::vector<float> output_buffer_;
  Ort::Value input_tensor_{nullptr};
  Ort::Value output_tensor_{nullptr};

  std::vector<std::string> class_names_;
  std::vector<int> active_classes_;

  // Preprocessing scratch, reused across calls.
  cv::Mat letterboxed_;
  cv::Mat letterboxed_f32_;
  cv::Mat channel_views_[3];
  cv::Size last_src_size_{0, 0};
  float scale_{1.0f};
  float pad_x_{0.0f};
  float pad_y_{0.0f};

  // Postprocessing scratch, reused across calls.
  std::vector<float> best_score_;
  std::vector<int> best_class_;
  std::vector<cv::Rect2d> nms_boxes_;
  std::vector<float> nms_scores_;
  std::vector<int> nms_classes_;
  std::vector<int> nms_keep_;
};

}  // namespace perception_assignment

#endif  // PERCEPTION_ASSIGNMENT__YOLO_DETECTOR_HPP_
