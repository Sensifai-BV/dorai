# shared_interfaces (example)

This folder is a stand-in for the project-wide `shared_interfaces` repository, which is still being created. It has the same structure, but contains only one dummy message, service and action (`Template`) instead of the real FORTIS interfaces.

```text
shared_interfaces/                 # repository root (later: the Git submodule)
├── interfaces.py                  # example loader for interfaces.yaml (not part of the package)
└── shared_interfaces/             # ROS 2 package
    ├── CMakeLists.txt             # lists every interface file to generate
    ├── package.xml
    ├── interfaces.yaml            # integration contract: endpoint names, types, QoS
    ├── msg/Template.msg
    ├── srv/Template.srv
    └── action/Template.action
```

## Use it in your ROS 2 workspace

Copy this whole folder into your workspace's `src/` folder (the place a submodule would go later), then build:

```bash
cp -r shared_interfaces <ros2_ws>/src/
cd <ros2_ws>
colcon build
source install/setup.bash
ros2 interface show shared_interfaces/msg/Template
```

Python code then imports the types with `from shared_interfaces.msg import Template` (likewise `.srv` and `.action`). After the build, `interfaces.yaml` is also installed in the package's share directory, see `get_package_share_directory("shared_interfaces")`.

[`interfaces.py`](interfaces.py) is an example of loading it in a node (endpoint lookup, type check, QoS profiles). It is not part of the package; copy it into your own and adapt it. It works unchanged with the `interfaces.yaml` of the real package once that exists.

Add `<depend>shared_interfaces</depend>` to your own package's `package.xml`.

## Add your own interface

1. Create the file in `msg/`, `srv/` or `action/` (CamelCase name, e.g. `msg/RobotStatus.msg`).
2. List it in `rosidl_generate_interfaces(...)` in `CMakeLists.txt`. If it uses types from another package (e.g. `sensor_msgs`), add that package to `DEPENDENCIES` and to `package.xml`.
3. Add each endpoint that uses it to `interfaces.yaml`.
4. Rebuild.

Keep a list of what you add: these additions must be submitted to the real `shared_interfaces` repository once it exists.

## In the Docker image

The package must be built inside your deployment image, like any other package in your workspace, e.g.:

```dockerfile
COPY src/ /ros2_ws/src/
RUN . /opt/ros/humble/setup.sh && cd /ros2_ws && colcon build
```
