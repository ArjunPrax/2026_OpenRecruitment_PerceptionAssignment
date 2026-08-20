#include "yolo_detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace perception_assignment
{
namespace
{

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point & start)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/// Hue windows (OpenCV HSV, hue in [0,179]) used by the optional colour gate.
/// Red wraps around the origin, so it needs two windows.
const std::unordered_map<std::string, std::vector<cv::Scalar>> & color_windows()
{
  static const std::unordered_map<std::string, std::vector<cv::Scalar>> kWindows = {
    {"red", {cv::Scalar(0, 90, 60), cv::Scalar(10, 255, 255),
        cv::Scalar(170, 90, 60), cv::Scalar(179, 255, 255)}},
    {"orange", {cv::Scalar(11, 90, 60), cv::Scalar(24, 255, 255)}},
    {"yellow", {cv::Scalar(25, 80, 60), cv::Scalar(34, 255, 255)}},
    {"green", {cv::Scalar(35, 60, 40), cv::Scalar(85, 255, 255)}},
    {"blue", {cv::Scalar(86, 70, 40), cv::Scalar(130, 255, 255)}},
    {"purple", {cv::Scalar(131, 60, 40), cv::Scalar(160, 255, 255)}},
  };
  return kWindows;
}

std::string to_lower(std::string value)
{
  std::transform(
    value.begin(), value.end(), value.begin(),
    [](unsigned char c) {return static_cast<char>(std::tolower(c));});
  return value;
}

/// Parses the `names` entry Ultralytics stores in the ONNX metadata, which is a
/// Python dict repr such as "{0: 'person', 1: 'bicycle', ...}".
std::vector<std::string> parse_names_metadata(const std::string & raw)
{
  std::vector<std::pair<int, std::string>> entries;
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t digit = raw.find_first_of("0123456789", pos);
    if (digit == std::string::npos) {break;}
    size_t end = digit;
    while (end < raw.size() && std::isdigit(static_cast<unsigned char>(raw[end]))) {++end;}
    const size_t colon = raw.find(':', end);
    if (colon == std::string::npos) {break;}
    const size_t quote = raw.find_first_of("'\"", colon);
    if (quote == std::string::npos) {break;}
    const size_t close = raw.find(raw[quote], quote + 1);
    if (close == std::string::npos) {break;}
    entries.emplace_back(std::stoi(raw.substr(digit, end - digit)),
      raw.substr(quote + 1, close - quote - 1));
    pos = close + 1;
  }
  if (entries.empty()) {return {};}

  int max_id = 0;
  for (const auto & entry : entries) {max_id = std::max(max_id, entry.first);}
  std::vector<std::string> names(static_cast<size_t>(max_id) + 1);
  for (const auto & entry : entries) {names[static_cast<size_t>(entry.first)] = entry.second;}
  return names;
}

}  // namespace

YoloDetector::YoloDetector(const DetectorOptions & options)
: options_(options)
{
  options_.target_color = to_lower(options_.target_color);
  if (!options_.target_color.empty() &&
    color_windows().find(options_.target_color) == color_windows().end())
  {
    throw std::invalid_argument("Unsupported target_color: " + options_.target_color);
  }

  build_session();
  query_io_layout();
  load_class_names();
  resolve_active_classes();

  letterboxed_.create(net_h_, net_w_, CV_8UC3);
  letterboxed_.setTo(cv::Scalar(114, 114, 114));
  letterboxed_f32_.create(net_h_, net_w_, CV_32FC3);

  const size_t plane = static_cast<size_t>(net_w_) * static_cast<size_t>(net_h_);
  input_buffer_.assign(3 * plane, 0.0f);
  // cv::split writes planes in BGR order, so point them at the R, G, B slices
  // of the CHW buffer to get the RGB layout the model expects without a copy.
  channel_views_[0] = cv::Mat(net_h_, net_w_, CV_32F, input_buffer_.data() + 2 * plane);
  channel_views_[1] = cv::Mat(net_h_, net_w_, CV_32F, input_buffer_.data() + 1 * plane);
  channel_views_[2] = cv::Mat(net_h_, net_w_, CV_32F, input_buffer_.data() + 0 * plane);

  const std::array<int64_t, 4> input_shape{1, 3, net_h_, net_w_};
  input_tensor_ = Ort::Value::CreateTensor<float>(
    memory_info_, input_buffer_.data(), input_buffer_.size(),
    input_shape.data(), input_shape.size());

  if (static_output_) {
    output_buffer_.assign(static_cast<size_t>(num_attrs_ * num_anchors_), 0.0f);
    const std::array<int64_t, 3> output_shape{1, num_attrs_, num_anchors_};
    output_tensor_ = Ort::Value::CreateTensor<float>(
      memory_info_, output_buffer_.data(), output_buffer_.size(),
      output_shape.data(), output_shape.size());
    best_score_.resize(static_cast<size_t>(num_anchors_));
    best_class_.resize(static_cast<size_t>(num_anchors_));
  }
}

void YoloDetector::build_session()
{
  session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_options_.SetExecutionMode(ORT_SEQUENTIAL);
  if (options_.intra_op_threads > 0) {
    session_options_.SetIntraOpNumThreads(options_.intra_op_threads);
  }

  if (options_.use_coreml) {
    try {
      // MLProgram is the modern CoreML format and keeps the graph in fp16.
      // Static input shapes let CoreML compile the model once, at start-up.
      //
      // CPUAndGPU rather than ALL: measured on an M4 Pro, the Neural Engine is
      // roughly 4x slower than the GPU for this graph, and letting CoreML pick
      // freely sometimes lands on it.
      session_options_.AppendExecutionProvider(
        "CoreML", {{"ModelFormat", "MLProgram"},
          {"MLComputeUnits", options_.coreml_compute_units},
          {"RequireStaticInputShapes", "1"}});
      backend_ = "CoreML (MLProgram, " + options_.coreml_compute_units + ")";
    } catch (const Ort::Exception &) {
      // Not built with CoreML, or not available on this platform.
      backend_ = "CPU";
    }
  }

  session_ = std::make_unique<Ort::Session>(env_, options_.model_path.c_str(), session_options_);
}

void YoloDetector::query_io_layout()
{
  Ort::AllocatorWithDefaultOptions allocator;
  if (session_->GetInputCount() != 1 || session_->GetOutputCount() < 1) {
    throw std::runtime_error("Expected a single-input, single-output YOLO model");
  }

  input_name_ = session_->GetInputNameAllocated(0, allocator).get();
  output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
  input_name_ptr_ = input_name_.c_str();
  output_name_ptr_ = output_name_.c_str();

  const auto input_shape =
    session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (input_shape.size() != 4) {
    throw std::runtime_error("Expected a 4D model input of shape [1, 3, H, W]");
  }
  if (input_shape[2] > 0) {net_h_ = static_cast<int>(input_shape[2]);}
  if (input_shape[3] > 0) {net_w_ = static_cast<int>(input_shape[3]);}

  const auto output_shape =
    session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (output_shape.size() != 3) {
    throw std::runtime_error("Expected a 3D model output of shape [1, 84, 8400]");
  }
  static_output_ = output_shape[1] > 0 && output_shape[2] > 0;
  if (!static_output_) {return;}

  // YOLOv8 exports as [1, 4 + num_classes, num_anchors]; some toolchains emit
  // the transpose. Detect the layout and record the matching element strides.
  if (output_shape[1] <= output_shape[2]) {
    num_attrs_ = output_shape[1];
    num_anchors_ = output_shape[2];
    anchor_step_ = 1;
    attr_step_ = num_anchors_;
  } else {
    num_anchors_ = output_shape[1];
    num_attrs_ = output_shape[2];
    anchor_step_ = num_attrs_;
    attr_step_ = 1;
  }
}

void YoloDetector::load_class_names()
{
  Ort::AllocatorWithDefaultOptions allocator;
  const auto metadata = session_->GetModelMetadata();
  if (const auto names = metadata.LookupCustomMetadataMapAllocated("names", allocator)) {
    class_names_ = parse_names_metadata(names.get());
  }

  const size_t expected = static_output_ && num_attrs_ > 4
    ? static_cast<size_t>(num_attrs_ - 4)
    : class_names_.size();
  // Fall back to numeric labels so an unlabelled model still produces output.
  if (class_names_.size() != expected) {
    class_names_.resize(expected);
    for (size_t i = 0; i < expected; ++i) {
      if (class_names_[i].empty()) {class_names_[i] = std::to_string(i);}
    }
  }
}

void YoloDetector::resolve_active_classes()
{
  if (options_.target_classes.empty()) {return;}

  for (const auto & wanted : options_.target_classes) {
    const std::string needle = to_lower(wanted);
    bool matched = false;
    for (size_t i = 0; i < class_names_.size(); ++i) {
      if (to_lower(class_names_[i]) == needle) {
        active_classes_.push_back(static_cast<int>(i));
        matched = true;
        break;
      }
    }
    if (!matched) {
      throw std::invalid_argument("Unknown target class: " + wanted);
    }
  }
  std::sort(active_classes_.begin(), active_classes_.end());
  active_classes_.erase(
    std::unique(active_classes_.begin(), active_classes_.end()), active_classes_.end());
}

void YoloDetector::warmup()
{
  StageTimings discarded;
  cv::Mat blank(net_h_, net_w_, CV_8UC3, cv::Scalar(114, 114, 114));
  detect(blank, discarded);
}

void YoloDetector::preprocess(const cv::Mat & bgr)
{
  const cv::Size src = bgr.size();
  scale_ = std::min(
    static_cast<float>(net_w_) / static_cast<float>(src.width),
    static_cast<float>(net_h_) / static_cast<float>(src.height));
  const int fit_w = std::max(1, static_cast<int>(std::round(src.width * scale_)));
  const int fit_h = std::max(1, static_cast<int>(std::round(src.height * scale_)));
  pad_x_ = static_cast<float>(net_w_ - fit_w) * 0.5f;
  pad_y_ = static_cast<float>(net_h_ - fit_h) * 0.5f;

  // The letterbox border only needs repainting when the source geometry
  // changes; the fitted region is fully overwritten on every call.
  if (src != last_src_size_) {
    letterboxed_.setTo(cv::Scalar(114, 114, 114));
    last_src_size_ = src;
  }

  const cv::Rect roi(
    static_cast<int>(std::round(pad_x_)), static_cast<int>(std::round(pad_y_)), fit_w, fit_h);
  cv::Mat destination = letterboxed_(roi);
  cv::resize(bgr, destination, roi.size(), 0, 0, cv::INTER_LINEAR);

  letterboxed_.convertTo(letterboxed_f32_, CV_32FC3, 1.0 / 255.0);
  cv::split(letterboxed_f32_, channel_views_);
}

void YoloDetector::decode(std::vector<Detection> & out)
{
  const float * data = static_output_
    ? output_buffer_.data()
    : output_tensor_.GetTensorData<float>();
  const size_t anchors = static_cast<size_t>(num_anchors_);

  best_score_.assign(anchors, -1.0f);
  best_class_.assign(anchors, -1);

  // Reduce over class rows rather than per anchor: each row is contiguous, so
  // this walks the tensor sequentially and vectorises. When a class filter is
  // set only the requested rows are touched, which is where most of the
  // postprocessing cost disappears for narrow queries.
  const auto reduce_class = [&](int class_id) {
      const float * row = data + static_cast<int64_t>(4 + class_id) * attr_step_;
      for (size_t a = 0; a < anchors; ++a) {
        const float score = row[static_cast<int64_t>(a) * anchor_step_];
        if (score > best_score_[a]) {
          best_score_[a] = score;
          best_class_[a] = class_id;
        }
      }
    };

  if (active_classes_.empty()) {
    const int classes = static_cast<int>(num_attrs_ - 4);
    for (int c = 0; c < classes; ++c) {reduce_class(c);}
  } else {
    for (const int c : active_classes_) {reduce_class(c);}
  }

  nms_boxes_.clear();
  nms_scores_.clear();
  nms_classes_.clear();

  const float * cx_row = data + 0 * attr_step_;
  const float * cy_row = data + 1 * attr_step_;
  const float * w_row = data + 2 * attr_step_;
  const float * h_row = data + 3 * attr_step_;

  const float image_w = static_cast<float>(last_src_size_.width);
  const float image_h = static_cast<float>(last_src_size_.height);

  // Boxes are only decoded for anchors that already cleared the threshold.
  for (size_t a = 0; a < anchors; ++a) {
    if (best_score_[a] < options_.conf_threshold) {continue;}
    const int64_t offset = static_cast<int64_t>(a) * anchor_step_;
    const float w = w_row[offset] / scale_;
    const float h = h_row[offset] / scale_;
    const float cx = (cx_row[offset] - pad_x_) / scale_;
    const float cy = (cy_row[offset] - pad_y_) / scale_;

    // Objects touching the frame edge extrapolate past it, so clip to the image.
    const float x1 = std::clamp(cx - w * 0.5f, 0.0f, image_w);
    const float y1 = std::clamp(cy - h * 0.5f, 0.0f, image_h);
    const float x2 = std::clamp(cx + w * 0.5f, 0.0f, image_w);
    const float y2 = std::clamp(cy + h * 0.5f, 0.0f, image_h);
    if (x2 <= x1 || y2 <= y1) {continue;}

    nms_boxes_.emplace_back(x1, y1, x2 - x1, y2 - y1);
    nms_scores_.push_back(best_score_[a]);
    nms_classes_.push_back(best_class_[a]);
  }

  nms_keep_.clear();
  if (!nms_boxes_.empty()) {
    cv::dnn::NMSBoxesBatched(
      nms_boxes_, nms_scores_, nms_classes_,
      options_.conf_threshold, options_.iou_threshold, nms_keep_);
  }

  out.clear();
  out.reserve(nms_keep_.size());
  for (const int index : nms_keep_) {
    const cv::Rect2d & box = nms_boxes_[static_cast<size_t>(index)];
    Detection detection;
    detection.box = cv::Rect2f(
      static_cast<float>(box.x), static_cast<float>(box.y),
      static_cast<float>(box.width), static_cast<float>(box.height));
    detection.score = nms_scores_[static_cast<size_t>(index)];
    detection.class_id = nms_classes_[static_cast<size_t>(index)];
    detection.class_name = static_cast<size_t>(detection.class_id) < class_names_.size()
      ? class_names_[static_cast<size_t>(detection.class_id)]
      : std::to_string(detection.class_id);
    out.push_back(std::move(detection));
  }
}

bool YoloDetector::color_matches(const cv::Mat & bgr, const cv::Rect & roi) const
{
  const cv::Rect clipped = roi & cv::Rect(0, 0, bgr.cols, bgr.rows);
  if (clipped.width <= 0 || clipped.height <= 0) {return false;}

  cv::Mat hsv;
  cv::cvtColor(bgr(clipped), hsv, cv::COLOR_BGR2HSV);

  const auto & windows = color_windows().at(options_.target_color);
  cv::Mat mask, window_mask;
  for (size_t i = 0; i + 1 < windows.size(); i += 2) {
    cv::inRange(hsv, windows[i], windows[i + 1], window_mask);
    if (mask.empty()) {
      mask = window_mask.clone();
    } else {
      cv::bitwise_or(mask, window_mask, mask);
    }
  }

  const double matching = cv::countNonZero(mask);
  return matching / static_cast<double>(clipped.area()) >= options_.color_ratio;
}

std::vector<Detection> YoloDetector::detect(const cv::Mat & bgr, StageTimings & timings)
{
  std::vector<Detection> detections;

  auto stage_start = Clock::now();
  preprocess(bgr);
  timings.preprocess_ms = ms_since(stage_start);

  stage_start = Clock::now();
  if (static_output_) {
    session_->Run(
      Ort::RunOptions{nullptr}, &input_name_ptr_, &input_tensor_, 1,
      &output_name_ptr_, &output_tensor_, 1);
  } else {
    auto outputs = session_->Run(
      Ort::RunOptions{nullptr}, &input_name_ptr_, &input_tensor_, 1, &output_name_ptr_, 1);
    output_tensor_ = std::move(outputs.front());
    const auto shape = output_tensor_.GetTensorTypeAndShapeInfo().GetShape();
    num_attrs_ = shape[1];
    num_anchors_ = shape[2];
    anchor_step_ = 1;
    attr_step_ = num_anchors_;
  }
  timings.inference_ms = ms_since(stage_start);

  stage_start = Clock::now();
  decode(detections);
  if (!options_.target_color.empty()) {
    detections.erase(
      std::remove_if(
        detections.begin(), detections.end(),
        [&](const Detection & d) {return !color_matches(bgr, cv::Rect(d.box));}),
      detections.end());
  }
  timings.postprocess_ms = ms_since(stage_start);

  return detections;
}

}  // namespace perception_assignment
