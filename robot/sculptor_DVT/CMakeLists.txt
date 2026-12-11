# 文件名称：CMakeLists.txt
# 作者：李佳欣
# 创建时间：2026-07-28 20:58:00 CST
# 功能说明：安装 Sculptor 机器人模型、网格、RViz 和关节名配置资源。
cmake_minimum_required(VERSION 3.8)
project(sculptor_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  config
  model
  rviz
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  enable_testing()
  add_test(NAME test_dvt_description
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dvt_description.py)
endif()

ament_package()
