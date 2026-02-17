"""ROS 2 integration for robot task planning."""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Path, OccupancyGrid
from std_msgs.msg import Header, String
from sensor_msgs.msg import LaserScan
import numpy as np
from typing import List, Optional, Dict, Any
import json

from .core import Position, GridEnvironment, PlanningResult
from .planners import BFSPlanner, AStarPlanner, RRTPlanner, RRTStarPlanner


class PlanningService:
    """ROS 2 service for path planning requests."""
    
    def __init__(self, node: Node) -> None:
        """Initialize planning service.
        
        Args:
            node: ROS 2 node
        """
        self.node = node
        self.planners: Dict[str, Any] = {}
        self.current_environment: Optional[GridEnvironment] = None
        
        # Initialize planners
        self._initialize_planners()
        
        # Create service
        self.service = self.node.create_service(
            'plan_path',
            self._plan_path_callback,
            qos_profile=QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE
            )
        )
        
        self.node.get_logger().info("Planning service initialized")
    
    def _initialize_planners(self) -> None:
        """Initialize available planners."""
        # Create a default environment for planner initialization
        default_env = GridEnvironment(width=10, height=10)
        
        self.planners = {
            'bfs': BFSPlanner(default_env),
            'astar': AStarPlanner(default_env),
            'rrt': RRTPlanner(default_env),
            'rrt_star': RRTStarPlanner(default_env)
        }
    
    def _plan_path_callback(self, request, response) -> Any:
        """Handle path planning service requests."""
        try:
            # Extract request parameters
            start_x = int(request.start.x)
            start_y = int(request.start.y)
            goal_x = int(request.goal.x)
            goal_y = int(request.goal.y)
            algorithm = request.algorithm.lower() if hasattr(request, 'algorithm') else 'astar'
            
            # Validate algorithm
            if algorithm not in self.planners:
                response.success = False
                response.message = f"Unknown algorithm: {algorithm}"
                response.path = Path()
                return response
            
            # Create positions
            start = Position(start_x, start_y)
            goal = Position(goal_x, goal_y)
            
            # Update environment if provided
            if hasattr(request, 'environment') and request.environment:
                self._update_environment_from_request(request.environment)
            
            # Plan path
            planner = self.planners[algorithm]
            result = planner.plan(start, goal)
            
            # Create response
            response.success = result.success
            response.message = f"Planning completed using {algorithm}"
            
            if result.success:
                # Convert path to ROS Path message
                path_msg = Path()
                path_msg.header = Header()
                path_msg.header.stamp = self.node.get_clock().now().to_msg()
                path_msg.header.frame_id = "map"
                
                for pos in result.path:
                    pose = PoseStamped()
                    pose.header = path_msg.header
                    pose.pose.position.x = float(pos.x)
                    pose.pose.position.y = float(pos.y)
                    pose.pose.position.z = 0.0
                    pose.pose.orientation.w = 1.0
                    path_msg.poses.append(pose)
                
                response.path = path_msg
                response.cost = result.cost
                response.planning_time = result.planning_time
                response.nodes_expanded = result.nodes_expanded
            else:
                response.path = Path()
                response.cost = float('inf')
                response.planning_time = result.planning_time
                response.nodes_expanded = result.nodes_expanded
            
            self.node.get_logger().info(
                f"Path planning request: {algorithm} from ({start_x}, {start_y}) to ({goal_x}, {goal_y}) - "
                f"Success: {result.success}, Time: {result.planning_time:.3f}s"
            )
            
        except Exception as e:
            self.node.get_logger().error(f"Error in path planning: {str(e)}")
            response.success = False
            response.message = f"Planning error: {str(e)}"
            response.path = Path()
        
        return response
    
    def _update_environment_from_request(self, env_data: str) -> None:
        """Update environment from request data."""
        try:
            env_dict = json.loads(env_data)
            width = env_dict.get('width', 10)
            height = env_dict.get('height', 10)
            obstacles = env_dict.get('obstacles', [])
            
            self.current_environment = GridEnvironment(
                width=width,
                height=height,
                obstacles=obstacles
            )
            
            # Update all planners with new environment
            for planner in self.planners.values():
                planner.env = self.current_environment
                
        except Exception as e:
            self.node.get_logger().warn(f"Failed to update environment: {str(e)}")


class PlanningNode(Node):
    """Main ROS 2 node for robot task planning."""
    
    def __init__(self) -> None:
        """Initialize the planning node."""
        super().__init__('robot_task_planning_node')
        
        # Initialize components
        self.planning_service = PlanningService(self)
        
        # Create publishers
        self.path_pub = self.create_publisher(
            Path,
            'planned_path',
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE
            )
        )
        
        self.status_pub = self.create_publisher(
            String,
            'planning_status',
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE
            )
        )
        
        # Create subscribers
        self.goal_sub = self.create_subscription(
            PoseStamped,
            'move_base_simple/goal',
            self._goal_callback,
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE
            )
        )
        
        self.laser_sub = self.create_subscription(
            LaserScan,
            'scan',
            self._laser_callback,
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE
            )
        )
        
        # Initialize state
        self.current_goal: Optional[PoseStamped] = None
        self.current_position: Optional[Position] = None
        self.laser_data: Optional[LaserScan] = None
        
        self.get_logger().info("Robot Task Planning Node started")
    
    def _goal_callback(self, msg: PoseStamped) -> None:
        """Handle goal messages."""
        self.current_goal = msg
        
        if self.current_position is not None:
            # Plan path to new goal
            start = self.current_position
            goal = Position(int(msg.pose.position.x), int(msg.pose.position.y))
            
            # Use A* planner by default
            planner = self.planning_service.planners['astar']
            result = planner.plan(start, goal)
            
            if result.success:
                # Publish planned path
                path_msg = Path()
                path_msg.header = Header()
                path_msg.header.stamp = self.get_clock().now().to_msg()
                path_msg.header.frame_id = msg.header.frame_id
                
                for pos in result.path:
                    pose = PoseStamped()
                    pose.header = path_msg.header
                    pose.pose.position.x = float(pos.x)
                    pose.pose.position.y = float(pos.y)
                    pose.pose.position.z = 0.0
                    pose.pose.orientation.w = 1.0
                    path_msg.poses.append(pose)
                
                self.path_pub.publish(path_msg)
                
                # Publish status
                status_msg = String()
                status_msg.data = f"Path planned successfully. Cost: {result.cost:.2f}, Time: {result.planning_time:.3f}s"
                self.status_pub.publish(status_msg)
                
                self.get_logger().info(f"Path planned to goal: {goal}")
            else:
                # Publish failure status
                status_msg = String()
                status_msg.data = "Path planning failed - no valid path found"
                self.status_pub.publish(status_msg)
                
                self.get_logger().warn("Path planning failed")
    
    def _laser_callback(self, msg: LaserScan) -> None:
        """Handle laser scan data for obstacle detection."""
        self.laser_data = msg
        
        # Update current position (simplified - in real implementation, 
        # this would come from odometry or localization)
        if self.current_position is None:
            self.current_position = Position(0, 0)
    
    def update_position(self, x: float, y: float) -> None:
        """Update robot position (for simulation/testing)."""
        self.current_position = Position(int(x), int(y))


class SafetyMonitor:
    """Safety monitoring for robot task planning."""
    
    def __init__(self, node: Node) -> None:
        """Initialize safety monitor.
        
        Args:
            node: ROS 2 node
        """
        self.node = node
        self.emergency_stop = False
        self.safety_limits = {
            'max_velocity': 1.0,
            'max_acceleration': 2.0,
            'min_obstacle_distance': 0.5
        }
        
        # Create emergency stop service
        self.emergency_stop_service = self.node.create_service(
            'emergency_stop',
            self._emergency_stop_callback
        )
        
        self.node.get_logger().info("Safety monitor initialized")
    
    def _emergency_stop_callback(self, request, response) -> Any:
        """Handle emergency stop requests."""
        self.emergency_stop = True
        response.success = True
        response.message = "Emergency stop activated"
        
        self.node.get_logger().warn("EMERGENCY STOP ACTIVATED")
        return response
    
    def check_safety_constraints(self, velocity: float, acceleration: float, obstacle_distance: float) -> bool:
        """Check if motion is within safety constraints."""
        if self.emergency_stop:
            return False
        
        return (
            abs(velocity) <= self.safety_limits['max_velocity'] and
            abs(acceleration) <= self.safety_limits['max_acceleration'] and
            obstacle_distance >= self.safety_limits['min_obstacle_distance']
        )
    
    def reset_emergency_stop(self) -> None:
        """Reset emergency stop status."""
        self.emergency_stop = False
        self.node.get_logger().info("Emergency stop reset")


def main(args=None) -> None:
    """Main function to run the ROS 2 node."""
    rclpy.init(args=args)
    
    try:
        node = PlanningNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down...")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
