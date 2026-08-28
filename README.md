# IntelligentRoboticsResit2026
Intelligent Robotics Resit - 2192085

Webots needed for simulation.
Pycharm needed for external controllers.
 install numpy and scipy packages (Webots did not allow)
 Pycharm itself may need configuration.

Set Turtlebot3 controller to <extern> in Webots scene tree.
Please run "task1_mapping.py" first, then "task2_monte.py"

Use Webots Display in simulation to see map building and particle localisation

task1_mapping.py
Controls:
Arrow keys for movement
'S' for save map

task2_monte.py
Controls:
Arrow keys for movement
'R' to reinitialise particles (If failure occurs and it doesn't correct itself after driving more)
(Note: when driving and watching display to see localisation, lightly tap movement buttons to see updates)


