#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <memory>
#include <chrono>

#include "object_detection_interfaces/srv/object_detection.hpp"
#include "object_detection_interfaces/msg/object_bounding_box.hpp"

using namespace std::chrono_literals;

class RealtimeDetector : public rclcpp::Node
{
public:
    RealtimeDetector() : Node("realtime_detector")
    {
        // 声明参数
        this->declare_parameter("camera_topic", "/image_raw");
        this->declare_parameter("frame_width", 640);
        this->declare_parameter("frame_height", 480);
        this->declare_parameter("show_statistics", true);
        this->declare_parameter("detection_confidence", 0.5);
        this->declare_parameter("window_name", "Real-time Person & Vehicle Detection");

        // 获取参数
        camera_topic_ = this->get_parameter("camera_topic").as_string();
        frame_width_ = this->get_parameter("frame_width").as_int();
        frame_height_ = this->get_parameter("frame_height").as_int();
        show_statistics_ = this->get_parameter("show_statistics").as_bool();
        detection_confidence_ = this->get_parameter("detection_confidence").as_double();
        window_name_ = this->get_parameter("window_name").as_string();

        // 初始化OpenCV窗口
        cv::namedWindow(window_name_, cv::WINDOW_AUTOSIZE);
        cv::moveWindow(window_name_, 100, 100);

        // 订阅摄像头图像
        image_subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
            camera_topic_, rclcpp::SensorDataQoS(),
            std::bind(&RealtimeDetector::image_callback, this, std::placeholders::_1));

        // 初始化检测器
        initialize_detector();

        // 初始化帧率计算
        last_fps_time_ = this->now();
        frame_count_ = 0;
        fps_ = 0.0;

        RCLCPP_INFO(this->get_logger(), "Real-time detector started");
        RCLCPP_INFO(this->get_logger(), "Subscribed to: %s", camera_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "Using OpenCV for real-time detection");
    }

    ~RealtimeDetector()
    {
        cv::destroyAllWindows();
    }

private:
    void initialize_detector()
    {
        // 初始化检测结果
        person_count_ = 0;
        vehicle_count_ = 0;

        RCLCPP_INFO(this->get_logger(), "Detector initialized");
    }

    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        auto start_time = std::chrono::high_resolution_clock::now();
        
        try
        {
            // 转换图像
            auto cv_bridge_ptr = cv_bridge::toCvCopy(msg, "bgr8");
            cv::Mat frame = cv_bridge_ptr->image;

            // 执行实时检测
            auto [person_detections, vehicle_detections] = detect_objects(frame);

            // 更新检测结果
            person_count_ = person_detections.size();
            vehicle_count_ = vehicle_detections.size();

            // 绘制检测结果
            cv::Mat display_frame = frame.clone();
            draw_detections(display_frame, person_detections, vehicle_detections);

            // 计算并显示帧率
            update_fps();
            if (show_statistics_) {
                draw_statistics(display_frame);
            }

            // 显示图像
            cv::imshow(window_name_, display_frame);
            cv::waitKey(1);

            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            
            RCLCPP_DEBUG(this->get_logger(), "Processing time: %ld ms, Detected: %d persons, %d vehicles", 
                        duration.count(), person_count_, vehicle_count_);

        }
        catch (const cv_bridge::Exception& e)
        {
            RCLCPP_ERROR(this->get_logger(), "CV bridge error: %s", e.what());
        }
    }

    std::pair<
        std::vector<object_detection_interfaces::msg::ObjectBoundingBox>,
        std::vector<object_detection_interfaces::msg::ObjectBoundingBox>
    > detect_objects(const cv::Mat& frame)
    {
        std::vector<object_detection_interfaces::msg::ObjectBoundingBox> person_detections;
        std::vector<object_detection_interfaces::msg::ObjectBoundingBox> vehicle_detections;

        try
        {
            // 使用OpenCV进行实时检测
            // 这里使用颜色和轮廓检测作为示例，可以替换为更先进的检测算法
            
            // 转换为HSV颜色空间
            cv::Mat hsv;
            cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

            // 检测人物（使用肤色检测作为示例）
            cv::Mat skin_mask;
            cv::inRange(hsv, cv::Scalar(0, 30, 60), cv::Scalar(20, 150, 255), skin_mask);
            
            // 形态学操作改善检测结果
            cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
            cv::morphologyEx(skin_mask, skin_mask, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(skin_mask, skin_mask, cv::MORPH_CLOSE, kernel);

            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(skin_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            for (const auto& contour : contours)
            {
                double area = cv::contourArea(contour);
                if (area > 500.0 && area < 50000.0)  // 合理的面积范围
                {
                    cv::Rect rect = cv::boundingRect(contour);
                    
                    // 过滤不合理的长宽比
                    double aspect_ratio = static_cast<double>(rect.width) / rect.height;
                    if (aspect_ratio > 0.3 && aspect_ratio < 1.5)  // 人物通常比较方正
                    {
                        object_detection_interfaces::msg::ObjectBoundingBox bbox;
                        bbox.x = rect.x;
                        bbox.y = rect.y;
                        bbox.width = rect.width;
                        bbox.height = rect.height;

                        // object_detection_interfaces::msg::ObjectBoundingBox detection;
                        bbox.label = "person";
                        bbox.confidence = std::min(0.9, area / 10000.0);  // 基于面积的置信度
                        // detection.bbox = bbox;

                        person_detections.push_back(bbox);
                    }
                }
            }

            // 检测车辆（使用蓝色和红色物体作为示例）
            cv::Mat vehicle_mask1, vehicle_mask2, vehicle_mask;
            cv::inRange(hsv, cv::Scalar(100, 50, 50), cv::Scalar(130, 255, 255), vehicle_mask1);  // 蓝色
            cv::inRange(hsv, cv::Scalar(0, 50, 50), cv::Scalar(10, 255, 255), vehicle_mask2);     // 红色
            cv::bitwise_or(vehicle_mask1, vehicle_mask2, vehicle_mask);

            // 形态学操作
            cv::morphologyEx(vehicle_mask, vehicle_mask, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(vehicle_mask, vehicle_mask, cv::MORPH_CLOSE, kernel);

            contours.clear();
            cv::findContours(vehicle_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            for (const auto& contour : contours)
            {
                double area = cv::contourArea(contour);
                if (area > 1000.0 && area < 100000.0)  // 车辆通常比人物大
                {
                    cv::Rect rect = cv::boundingRect(contour);
                    
                    // 过滤不合理的长宽比
                    double aspect_ratio = static_cast<double>(rect.width) / rect.height;
                    if (aspect_ratio > 0.8 && aspect_ratio < 3.0)  // 车辆通常比较宽
                    {
                        object_detection_interfaces::msg::ObjectBoundingBox bbox;
                        bbox.x = rect.x;
                        bbox.y = rect.y;
                        bbox.width = rect.width;
                        bbox.height = rect.height;

                        // person_vehicle_detection_srv::msg::VehicleDetection detection;
                        bbox.label = "vehicle";
                        bbox.confidence = std::min(0.9, area / 50000.0);  // 基于面积的置信度
                        // detection.bbox = bbox;

                        vehicle_detections.push_back(bbox);
                    }
                }
            }

        }
        catch (const cv::Exception& e)
        {
            RCLCPP_ERROR(this->get_logger(), "OpenCV error in detection: %s", e.what());
        }

        return {person_detections, vehicle_detections};
    }

    void draw_detections(cv::Mat& image, 
                        const std::vector<object_detection_interfaces::msg::ObjectBoundingBox>& person_detections,
                        const std::vector<object_detection_interfaces::msg::ObjectBoundingBox>& vehicle_detections)
    {
        // 绘制人物检测框（绿色）
        for (const auto& detection : person_detections) {
            if (detection.confidence >= detection_confidence_) {
                draw_bounding_box(image, detection, cv::Scalar(0, 255, 0), 
                                "Person: " + std::to_string(static_cast<int>(detection.confidence * 100)) + "%");
            }
        }

        // 绘制车辆检测框（蓝色）
        for (const auto& detection : vehicle_detections) {
            if (detection.confidence >= detection_confidence_) {
                draw_bounding_box(image, detection, cv::Scalar(255, 0, 0), 
                                "Vehicle: " + std::to_string(static_cast<int>(detection.confidence * 100)) + "%");
            }
        }
    }

    void draw_bounding_box(cv::Mat& image, 
                         const object_detection_interfaces::msg::ObjectBoundingBox& bbox,
                         const cv::Scalar& color, 
                         const std::string& label)
    {
        int x = bbox.x;
        int y = bbox.y;
        int width = bbox.width;
        int height = bbox.height;

        // 绘制矩形框
        cv::rectangle(image, cv::Point(x, y), cv::Point(x + width, y + height), color, 2);

        // 绘制标签背景
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(image, 
                     cv::Point(x, y - text_size.height - baseline - 5),
                     cv::Point(x + text_size.width, y),
                     color, -1);

        // 绘制标签文本
        cv::putText(image, label, 
                   cv::Point(x, y - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }

    void draw_statistics(cv::Mat& image)
    {
        int start_y = 30;
        int line_height = 25;

        // 创建半透明背景
        cv::Mat overlay = image.clone();
        cv::rectangle(overlay, 
                     cv::Point(10, 10),
                     cv::Point(300, 10 + line_height * 4 + 10),
                     cv::Scalar(0, 0, 0), -1);
        cv::addWeighted(overlay, 0.6, image, 0.4, 0, image);

        // 绘制统计信息
        std::string person_text = "Persons: " + std::to_string(person_count_);
        std::string vehicle_text = "Vehicles: " + std::to_string(vehicle_count_);
        std::string total_text = "Total: " + std::to_string(person_count_ + vehicle_count_);
        std::string fps_text = "FPS: " + std::to_string(static_cast<int>(fps_));

        cv::putText(image, person_text, 
                   cv::Point(20, start_y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

        cv::putText(image, vehicle_text, 
                   cv::Point(20, start_y + line_height),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);

        cv::putText(image, total_text, 
                   cv::Point(20, start_y + line_height * 2),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);

        cv::putText(image, fps_text, 
                   cv::Point(20, start_y + line_height * 3),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 0), 2);
    }

    void update_fps()
    {
        frame_count_++;
        auto current_time = this->now();
        auto elapsed = (current_time - last_fps_time_).seconds();

        if (elapsed >= 1.0) {  // 每秒更新一次FPS
            fps_ = frame_count_ / elapsed;
            frame_count_ = 0;
            last_fps_time_ = current_time;
        }
    }

    // 成员变量
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscription_;

    // 检测结果
    int person_count_;
    int vehicle_count_;

    // 帧率计算
    rclcpp::Time last_fps_time_;
    int frame_count_;
    double fps_;

    // 参数
    std::string camera_topic_;
    std::string window_name_;
    int frame_width_;
    int frame_height_;
    bool show_statistics_;
    double detection_confidence_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    
    auto node = std::make_shared<RealtimeDetector>();
    
    RCLCPP_INFO(node->get_logger(), "Real-time Person & Vehicle Detector");
    RCLCPP_INFO(node->get_logger(), "Press 'q' in the image window to exit");
    
    rclcpp::spin(node);
    
    rclcpp::shutdown();
    return 0;
}