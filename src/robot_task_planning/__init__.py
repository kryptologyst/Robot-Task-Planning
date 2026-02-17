"""Robot Task Planning - Modern Implementation

A comprehensive robot task planning system with advanced algorithms,
ROS 2 integration, and modern robotics practices.
"""

from .core import (
    Position,
    PlanningResult,
    Environment,
    GridEnvironment,
    Planner,
    SafetyLimits,
    CellType
)

from .planners import (
    BFSPlanner,
    AStarPlanner,
    RRTPlanner,
    RRTStarPlanner
)

from .visualization import (
    PlanningVisualizer,
    PlanningEvaluator,
    EvaluationMetrics
)

# ROS 2 integration (optional)
try:
    from .ros2_integration import (
        PlanningNode,
        PlanningService,
        SafetyMonitor
    )
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    # Create dummy classes for when ROS 2 is not available
    class PlanningNode:
        def __init__(self):
            raise ImportError("ROS 2 not available. Install rclpy to use ROS 2 features.")
    
    class PlanningService:
        def __init__(self):
            raise ImportError("ROS 2 not available. Install rclpy to use ROS 2 features.")
    
    class SafetyMonitor:
        def __init__(self):
            raise ImportError("ROS 2 not available. Install rclpy to use ROS 2 features.")

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

# Main exports
__all__ = [
    # Core classes
    "Position",
    "PlanningResult", 
    "Environment",
    "GridEnvironment",
    "Planner",
    "SafetyLimits",
    "CellType",
    
    # Planning algorithms
    "BFSPlanner",
    "AStarPlanner", 
    "RRTPlanner",
    "RRTStarPlanner",
    
    # Visualization and evaluation
    "PlanningVisualizer",
    "PlanningEvaluator",
    "EvaluationMetrics",
    
    # ROS 2 integration
    "PlanningNode",
    "PlanningService", 
    "SafetyMonitor",
]
