<?xml version="1.0"?>
<launch>
  <!-- Robot Task Planning Demo Launch File -->
  
  <!-- Parameters -->
  <arg name="use_sim_time" default="false"/>
  <arg name="world_file" default="$(find robot_task_planning)/worlds/simple_world.world"/>
  <arg name="robot_model" default="$(find robot_task_planning)/robots/simple_robot.urdf"/>
  
  <!-- Set use_sim_time parameter -->
  <param name="use_sim_time" value="$(arg use_sim_time)"/>
  
  <!-- Launch planning node -->
  <node name="robot_task_planning_node" 
        pkg="robot_task_planning" 
        type="planning_node.py" 
        output="screen">
    <param name="max_velocity" value="1.0"/>
    <param name="max_acceleration" value="2.0"/>
    <param name="emergency_stop_distance" value="0.5"/>
  </node>
  
  <!-- Launch RViz for visualization -->
  <node name="rviz" 
        pkg="rviz2" 
        type="rviz2" 
        args="-d $(find robot_task_planning)/config/planning_demo.rviz"
        output="screen"/>
  
  <!-- Launch static transform publisher for map frame -->
  <node name="map_to_odom" 
        pkg="tf2_ros" 
        type="static_transform_publisher" 
        args="0 0 0 0 0 0 map odom"/>
  
  <!-- Launch robot state publisher -->
  <node name="robot_state_publisher" 
        pkg="robot_state_publisher" 
        type="robot_state_publisher">
    <param name="robot_description" command="$(find xacro)/xacro $(arg robot_model)"/>
  </node>
  
  <!-- Launch safety monitor -->
  <node name="safety_monitor" 
        pkg="robot_task_planning" 
        type="safety_monitor.py" 
        output="screen"/>
  
</launch>
