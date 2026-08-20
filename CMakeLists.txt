cmake_minimum_required(VERSION 3.16)
project(perception_assignment CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
  add_compile_options($<$<CONFIG:Release>:-O3>)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_srvs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

# --- ONNX Runtime -----------------------------------------------------------
# Point CMake at an ONNX Runtime install with -DONNXRUNTIME_ROOT=/path/to/onnxruntime
# or by exporting ONNXRUNTIME_ROOT. System installs are picked up automatically.
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime install prefix")

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_ROOT}/include /usr/local/include /usr/include /opt/homebrew/include
  PATH_SUFFIXES onnxruntime onnxruntime/core/session)

find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  HINTS ${ONNXRUNTIME_ROOT}/lib /usr/local/lib /usr/lib /opt/homebrew/lib)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR
    "ONNX Runtime not found. Install it and re-run with "
    "-DONNXRUNTIME_ROOT=/path/to/onnxruntime (the directory holding include/ and lib/).")
endif()

get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
message(STATUS "ONNX Runtime headers: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIBRARY}")

# --- C++ node ---------------------------------------------------------------
add_executable(yolo_service_node
  src/yolo_service_node.cpp
  src/yolo_detector.cpp)

target_include_directories(yolo_service_node PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${ONNXRUNTIME_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS})

# Some binary ROS distributions (notably the conda-forge / RoboStack packages
# used on macOS) list the rosidl Python binding libraries in the transitive link
# interface of rclcpp and of the message packages. Those libraries expect
# libpython to be loaded already, so a plain C++ executable that links them
# aborts at start-up on an unresolved Python symbol. A C++ node never needs
# them, so drop them from the imported targets before linking.
function(strip_rosidl_python_bindings target)
  if(NOT TARGET ${target})
    return()
  endif()
  get_target_property(already_stripped ${target} ROSIDL_PY_BINDINGS_STRIPPED)
  if(already_stripped)
    return()
  endif()
  set_property(TARGET ${target} PROPERTY ROSIDL_PY_BINDINGS_STRIPPED TRUE)

  get_target_property(dependencies ${target} INTERFACE_LINK_LIBRARIES)
  if(NOT dependencies)
    return()
  endif()

  set(kept "")
  foreach(dependency IN LISTS dependencies)
    if(dependency MATCHES "rosidl_generator_py")
      continue()
    endif()
    list(APPEND kept "${dependency}")
    strip_rosidl_python_bindings("${dependency}")
  endforeach()
  set_property(TARGET ${target} PROPERTY INTERFACE_LINK_LIBRARIES "${kept}")
endfunction()

# Message packages export a <pkg>_TARGETS variable from Jazzy onwards. Where it
# exists, link those targets directly rather than through
# ament_target_dependencies, which pulls in the Python binding libraries.
# Humble predates the convention, so fall back to the classic call there.
if(DEFINED std_srvs_TARGETS AND DEFINED vision_msgs_TARGETS)
  set(MESSAGE_TARGETS ${std_srvs_TARGETS} ${vision_msgs_TARGETS})
  list(REMOVE_DUPLICATES MESSAGE_TARGETS)
  foreach(dependency IN ITEMS rclcpp::rclcpp ament_index_cpp::ament_index_cpp
      LISTS MESSAGE_TARGETS)
    strip_rosidl_python_bindings(${dependency})
  endforeach()
  list(FILTER MESSAGE_TARGETS EXCLUDE REGEX "rosidl_generator_py")

  target_link_libraries(yolo_service_node
    rclcpp::rclcpp
    ament_index_cpp::ament_index_cpp
    ${MESSAGE_TARGETS}
    ${ONNXRUNTIME_LIBRARY}
    ${OpenCV_LIBS})
else()
  target_link_libraries(yolo_service_node
    ${ONNXRUNTIME_LIBRARY}
    ${OpenCV_LIBS})
  ament_target_dependencies(yolo_service_node
    rclcpp
    std_srvs
    vision_msgs
    ament_index_cpp)
endif()

# Keep the ONNX Runtime shared library resolvable from the installed binary.
# INSTALL_RPATH_USE_LINK_PATH appends the directories of the other linked
# libraries, so the ROS runtime stays resolvable without relying on the
# DYLD_LIBRARY_PATH / LD_LIBRARY_PATH exported by the workspace setup script.
set_target_properties(yolo_service_node PROPERTIES
  INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}"
  INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS yolo_service_node
  DESTINATION lib/${PROJECT_NAME})

# --- Python helper nodes ----------------------------------------------------
ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS perception_assignment/image_publisher_node.py
  DESTINATION lib/${PROJECT_NAME} RENAME image_publisher_node)
install(PROGRAMS perception_assignment/yolo_visualizer_node.py
  DESTINATION lib/${PROJECT_NAME} RENAME yolo_visualizer_node)

# --- Resources --------------------------------------------------------------
install(DIRECTORY models data launch rviz
  DESTINATION share/${PROJECT_NAME})

ament_package()
