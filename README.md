# Robot Task Planning

## Overview

This project implements a comprehensive robot task planning system with advanced pathfinding algorithms, ROS 2 integration, and modern robotics practices. The system supports multiple planning algorithms including BFS, A*, RRT*, and hierarchical task planning.

## Features

- **Advanced Planning Algorithms**: BFS, A*, RRT*, hierarchical task planning
- **ROS 2 Integration**: Full ROS 2 support with proper message types and services
- **Simulation Support**: PyBullet integration for realistic robot simulation
- **Modern Architecture**: Type hints, comprehensive testing, and clean code structure
- **Safety Features**: Velocity limits, collision detection, and emergency stops
- **Evaluation Metrics**: Comprehensive benchmarking and performance analysis

## Quick Start

### Prerequisites

- Python 3.10+
- ROS 2 Humble/Iron
- PyBullet (for simulation)

### Installation

```bash
# Clone and install
git clone https://github.com/kryptologyst/Robot-Task-Planning.git
cd Robot-Task-Planning
pip install -e .

# Install ROS 2 dependencies
sudo apt install ros-humble-nav2-bringup ros-humble-moveit2
```

### Basic Usage

```python
from robot_task_planning.planners import AStarPlanner
from robot_task_planning.environments import GridEnvironment

# Create environment
env = GridEnvironment(size=(10, 10), obstacles=[(5, 5), (6, 6)])

# Create planner
planner = AStarPlanner(env)

# Plan path
path = planner.plan(start=(0, 0), goal=(9, 9))
print(f"Path found: {path}")
```

### ROS 2 Usage

```bash
# Launch the planning node
ros2 launch robot_task_planning planning_demo.launch.py

# In another terminal, request a plan
ros2 service call /plan_path robot_task_planning_msgs/srv/PlanPath "{start: {x: 0, y: 0}, goal: {x: 9, y: 9}}"
```

## Architecture

### Core Components

- **Planners**: Pathfinding algorithms (BFS, A*, RRT*, etc.)
- **Controllers**: Robot motion control and execution
- **Environments**: Grid-based and continuous environments
- **Simulation**: PyBullet integration for realistic physics
- **Evaluation**: Comprehensive metrics and benchmarking

### Directory Structure

```
src/robot_task_planning/
├── planners/          # Pathfinding algorithms
├── controllers/       # Motion control
├── environments/      # Environment definitions
├── simulation/        # PyBullet integration
├── utils/            # Utility functions
└── ros2/             # ROS 2 nodes and services

robots/
├── urdf/             # Robot descriptions
├── meshes/           # 3D models
└── moveit/           # MoveIt configurations

launch/               # ROS 2 launch files
config/               # Configuration files
tests/                # Unit tests
assets/               # Visualizations and demos
```

## Planning Algorithms

### Supported Algorithms

1. **Breadth-First Search (BFS)**: Guaranteed shortest path in unweighted graphs
2. **A***: Optimal pathfinding with heuristics
3. **RRT***: Sampling-based planning for continuous spaces
4. **Hierarchical Task Planning**: High-level task decomposition

### Performance Comparison

| Algorithm | Optimality | Completeness | Computational Cost |
|-----------|------------|--------------|-------------------|
| BFS       | Optimal    | Complete     | O(b^d)           |
| A*        | Optimal    | Complete     | O(b^d)           |
| RRT*      | Asymptotic | Probabilistic| O(n log n)       |

## Safety and Limitations

**IMPORTANT DISCLAIMER**: This software is for research and educational purposes only. Do not use on real robots without proper safety measures, expert review, and comprehensive testing.

### Safety Features

- Velocity and acceleration limits
- Collision detection and avoidance
- Emergency stop capabilities
- Simulation-first approach

### Known Limitations

- Limited to 2D grid environments in basic mode
- No dynamic obstacle handling
- Simplified robot dynamics
- Requires expert review for real-world deployment

## Evaluation Metrics

### Path Planning Metrics

- **Success Rate**: Percentage of successful pathfinding attempts
- **Path Length**: Distance of planned path vs optimal
- **Planning Time**: Computational time for path generation
- **Smoothness**: Path curvature and jerk metrics

### Control Metrics

- **Tracking Error**: RMSE of position/velocity tracking
- **Settling Time**: Time to reach goal within tolerance
- **Control Effort**: Total energy consumption
- **Stability**: Stability margins and robustness

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with proper tests
4. Run the test suite: `pytest tests/`
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this work in your research, please cite:

```bibtex
@software{robot_task_planning,
  title={Robot Task Planning},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Robot-Task-Planning}
}
```
# Robot-Task-Planning
