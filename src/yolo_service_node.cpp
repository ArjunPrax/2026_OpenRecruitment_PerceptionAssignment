// On-demand YOLO detection service.
//
// The node stays completely idle after construction: it owns no timer and no
// subscription, so inference runs only inside the /yolo_detector/trigger_inference
// service callback, exactly once per request.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "yolo_detector.hpp"

namespace perception_assignment
{
namespace
{

constexpr size_t kLatencyWindow = 100;

std::string join(const std::vector<std::string> & values, const char * separator)
{
  std::string joined;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {joined += separator;}
    joined += values[i];
  }
  return joined;
}

std::string format_ms(const char * label, double value)
{
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%s=%.2fms", label, value);
  return buffer;
}

}  // namespace

class YoloServiceNode : public rclcpp::Node
{
public:
  YoloServiceNode()
  : Node("yolo_service_node")
  {
    const std::string share = ament_index_cpp::get_package_share_directory("perception_assignment");

    declare_parameter<std::string>("model_path", share + "/models/yolov8n.onnx");
    declare_parameter<std::string>("image_path", share + "/data/image_1.jpg");
    declare_parameter<std::string>("frame_id", "camera");
    declare_parameter<double>("conf_thres", 0.5);
    declare_parameter<double>("iou_thres", 0.45);
    declare_parameter<std::vector<std::string>>("target_classes", std::vector<std::string>{});
    declare_parameter<std::string>("target_color", "");
    declare_parameter<double>("color_ratio", 0.25);
    declare_parameter<bool>("use_coreml", true);
    declare_parameter<std::string>("coreml_compute_units", "CPUAndGPU");
    declare_parameter<int>("intra_op_threads", 0);
    // Off by default: a warm-up pass is still an inference, and the assignment
    // requires inference to happen only on trigger. Enable it when you care
    // about steady-state latency from the very first request.
    declare_parameter<bool>("warmup", false);

    DetectorOptions options;
    options.model_path = get_parameter("model_path").as_string();
    options.conf_threshold = static_cast<float>(get_parameter("conf_thres").as_double());
    options.iou_threshold = static_cast<float>(get_parameter("iou_thres").as_double());
    options.target_classes = get_parameter("target_classes").as_string_array();
    options.target_color = get_parameter("target_color").as_string();
    options.color_ratio = static_cast<float>(get_parameter("color_ratio").as_double());
    options.use_coreml = get_parameter("use_coreml").as_bool();
    options.coreml_compute_units = get_parameter("coreml_compute_units").as_string();
    options.intra_op_threads = get_parameter("intra_op_threads").as_int();

    RCLCPP_INFO(get_logger(), "Loading model: %s", options.model_path.c_str());
    detector_ = std::make_unique<YoloDetector>(options);

    const cv::Size input = detector_->input_size();
    RCLCPP_INFO(
      get_logger(), "Backend: %s | input %dx%d | %zu classes",
      detector_->backend().c_str(), input.width, input.height, detector_->num_classes());
    if (!options.target_classes.empty()) {
      RCLCPP_INFO(
        get_logger(), "Class filter: %s (%zu of %zu class rows scored)",
        join(options.target_classes, ", ").c_str(),
        detector_->active_classes().size(), detector_->num_classes());
    }
    if (!options.target_color.empty()) {
      RCLCPP_INFO(get_logger(), "Colour filter: %s", options.target_color.c_str());
    }

    if (get_parameter("warmup").as_bool()) {
      const auto start = std::chrono::steady_clock::now();
      detector_->warmup();
      RCLCPP_INFO(
        get_logger(), "Warm-up pass took %.1f ms",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }

    publisher_ = create_publisher<vision_msgs::msg::Detection2DArray>("/yolo/detections", 10);
    service_ = create_service<std_srvs::srv::Trigger>(
      "/yolo_detector/trigger_inference",
      std::bind(&YoloServiceNode::trigger_callback, this, std::placeholders::_1,
      std::placeholders::_2));

    RCLCPP_INFO(get_logger(), "yolo_service_node ready. Idle until triggered.");
  }

private:
  void trigger_callback(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    const std::string image_path = get_parameter("image_path").as_string();

    const auto request_start = std::chrono::steady_clock::now();
    const cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    const double read_ms =
      std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - request_start).count();

    if (image.empty()) {
      response->success = false;
      response->message = "Failed to read image at " + image_path;
      RCLCPP_ERROR(get_logger(), "%s", response->message.c_str());
      return;
    }

    StageTimings timings;
    std::vector<Detection> detections;
    try {
      detections = detector_->detect(image, timings);
    } catch (const std::exception & error) {
      response->success = false;
      response->message = std::string("Inference failed: ") + error.what();
      RCLCPP_ERROR(get_logger(), "%s", response->message.c_str());
      return;
    }

    publisher_->publish(build_message(detections));

    latencies_.push_back(timings.total_ms());
    if (latencies_.size() > kLatencyWindow) {latencies_.pop_front();}
    const double mean =
      std::accumulate(latencies_.begin(), latencies_.end(), 0.0) /
      static_cast<double>(latencies_.size());

    const std::string summary =
      std::to_string(detections.size()) + " detection(s) | " +
      format_ms("read", read_ms) + " " +
      format_ms("pre", timings.preprocess_ms) + " " +
      format_ms("infer", timings.inference_ms) + " " +
      format_ms("post", timings.postprocess_ms) + " " +
      format_ms("total", timings.total_ms()) + " | " +
      format_ms("mean", mean) + " over " + std::to_string(latencies_.size()) + " run(s)";

    RCLCPP_INFO(get_logger(), "%s [%s]", summary.c_str(), image_path.c_str());
    for (const auto & detection : detections) {
      RCLCPP_INFO(
        get_logger(), "  %-14s %.2f  [%.0f, %.0f, %.0f, %.0f]",
        detection.class_name.c_str(), detection.score,
        detection.box.x, detection.box.y, detection.box.width, detection.box.height);
    }

    response->success = true;
    response->message = summary;
  }

  vision_msgs::msg::Detection2DArray build_message(
    const std::vector<Detection> & detections) const
  {
    vision_msgs::msg::Detection2DArray message;
    message.header.stamp = now();
    message.header.frame_id = get_parameter("frame_id").as_string();
    message.detections.reserve(detections.size());

    for (const auto & detection : detections) {
      vision_msgs::msg::Detection2D entry;
      entry.header = message.header;
      entry.id = detection.class_name;

      entry.bbox.center.position.x = detection.box.x + detection.box.width * 0.5;
      entry.bbox.center.position.y = detection.box.y + detection.box.height * 0.5;
      entry.bbox.center.theta = 0.0;
      entry.bbox.size_x = detection.box.width;
      entry.bbox.size_y = detection.box.height;

      vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
      hypothesis.hypothesis.class_id = detection.class_name;
      hypothesis.hypothesis.score = detection.score;
      hypothesis.pose.pose.position.x = entry.bbox.center.position.x;
      hypothesis.pose.pose.position.y = entry.bbox.center.position.y;
      hypothesis.pose.pose.orientation.w = 1.0;
      entry.results.push_back(hypothesis);

      message.detections.push_back(std::move(entry));
    }

    return message;
  }

  std::unique_ptr<YoloDetector> detector_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr publisher_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr service_;
  std::deque<double> latencies_;
};

}  // namespace perception_assignment

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<perception_assignment::YoloServiceNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("yolo_service_node"), "Startup failed: %s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
