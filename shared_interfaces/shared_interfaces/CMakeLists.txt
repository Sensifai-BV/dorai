cmake_minimum_required(VERSION 3.8)
project(shared_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# Every .msg/.srv/.action file must be listed here to be generated.
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Template.msg"
  "srv/Template.srv"
  "action/Template.action"
  DEPENDENCIES std_msgs
)

# Installs the contract so it can be found with get_package_share_directory("shared_interfaces").
install(FILES interfaces.yaml DESTINATION share/${PROJECT_NAME})

ament_package()
