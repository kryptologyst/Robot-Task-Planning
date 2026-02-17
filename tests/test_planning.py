"""Test suite for robot task planning system."""

import pytest
import numpy as np
from typing import List, Tuple

from robot_task_planning import (
    Position,
    GridEnvironment,
    BFSPlanner,
    AStarPlanner,
    RRTPlanner,
    RRTStarPlanner,
    PlanningResult,
    SafetyLimits
)


class TestPosition:
    """Test cases for Position class."""
    
    def test_position_creation(self):
        """Test position creation and basic operations."""
        pos1 = Position(1, 2)
        pos2 = Position(3, 4)
        
        assert pos1.x == 1
        assert pos1.y == 2
        
        # Test addition
        pos3 = pos1 + pos2
        assert pos3.x == 4
        assert pos3.y == 6
        
        # Test subtraction
        pos4 = pos2 - pos1
        assert pos4.x == 2
        assert pos4.y == 2
        
        # Test equality
        assert pos1 == Position(1, 2)
        assert pos1 != pos2
        
        # Test distance calculation
        assert pos1.distance_to(pos2) == pytest.approx(np.sqrt(8), abs=1e-6)
        assert pos1.manhattan_distance_to(pos2) == 4


class TestGridEnvironment:
    """Test cases for GridEnvironment class."""
    
    def test_environment_creation(self):
        """Test environment creation."""
        env = GridEnvironment(width=5, height=5)
        
        assert env.width == 5
        assert env.height == 5
        assert env.start == Position(0, 0)
        assert env.goal == Position(4, 4)
    
    def test_obstacle_placement(self):
        """Test obstacle placement."""
        obstacles = [(1, 1), (2, 2), (3, 3)]
        env = GridEnvironment(width=5, height=5, obstacles=obstacles)
        
        assert not env.is_valid_position(Position(1, 1))
        assert not env.is_valid_position(Position(2, 2))
        assert not env.is_valid_position(Position(3, 3))
        assert env.is_valid_position(Position(0, 0))
        assert env.is_valid_position(Position(4, 4))
    
    def test_neighbor_detection(self):
        """Test neighbor detection."""
        env = GridEnvironment(width=3, height=3)
        
        # Test center position
        neighbors = env.get_neighbors(Position(1, 1))
        expected = [Position(0, 1), Position(2, 1), Position(1, 0), Position(1, 2)]
        
        assert len(neighbors) == 4
        for neighbor in expected:
            assert neighbor in neighbors
    
    def test_boundary_validation(self):
        """Test boundary validation."""
        env = GridEnvironment(width=3, height=3)
        
        # Valid positions
        assert env.is_valid_position(Position(0, 0))
        assert env.is_valid_position(Position(2, 2))
        
        # Invalid positions (out of bounds)
        assert not env.is_valid_position(Position(-1, 0))
        assert not env.is_valid_position(Position(0, -1))
        assert not env.is_valid_position(Position(3, 0))
        assert not env.is_valid_position(Position(0, 3))


class TestBFSPlanner:
    """Test cases for BFS planner."""
    
    def test_bfs_simple_path(self):
        """Test BFS on a simple path."""
        env = GridEnvironment(width=3, height=3)
        planner = BFSPlanner(env)
        
        result = planner.plan(Position(0, 0), Position(2, 2))
        
        assert result.success
        assert result.algorithm == "BFS"
        assert len(result.path) > 0
        assert result.path[0] == Position(0, 0)
        assert result.path[-1] == Position(2, 2)
    
    def test_bfs_no_path(self):
        """Test BFS when no path exists."""
        obstacles = [(1, 0), (1, 1), (1, 2)]  # Block the middle column
        env = GridEnvironment(width=3, height=3, obstacles=obstacles)
        planner = BFSPlanner(env)
        
        result = planner.plan(Position(0, 0), Position(2, 0))
        
        assert not result.success
        assert len(result.path) == 0
    
    def test_bfs_same_start_goal(self):
        """Test BFS with same start and goal."""
        env = GridEnvironment(width=3, height=3)
        planner = BFSPlanner(env)
        
        result = planner.plan(Position(1, 1), Position(1, 1))
        
        assert result.success
        assert len(result.path) == 1
        assert result.path[0] == Position(1, 1)
        assert result.cost == 0.0


class TestAStarPlanner:
    """Test cases for A* planner."""
    
    def test_astar_simple_path(self):
        """Test A* on a simple path."""
        env = GridEnvironment(width=3, height=3)
        planner = AStarPlanner(env)
        
        result = planner.plan(Position(0, 0), Position(2, 2))
        
        assert result.success
        assert result.algorithm == "A*"
        assert len(result.path) > 0
        assert result.path[0] == Position(0, 0)
        assert result.path[-1] == Position(2, 2)
    
    def test_astar_optimality(self):
        """Test A* optimality on simple case."""
        env = GridEnvironment(width=3, height=3)
        planner = AStarPlanner(env)
        
        result = planner.plan(Position(0, 0), Position(2, 0))
        
        assert result.success
        # Should find optimal path (straight line)
        assert len(result.path) == 3
        assert result.path == [Position(0, 0), Position(1, 0), Position(2, 0)]


class TestRRTPlanner:
    """Test cases for RRT planner."""
    
    def test_rrt_basic_functionality(self):
        """Test basic RRT functionality."""
        env = GridEnvironment(width=5, height=5)
        planner = RRTPlanner(env, max_iterations=100)
        
        result = planner.plan(Position(0, 0), Position(4, 4))
        
        # RRT is probabilistic, so we just check it runs without error
        assert result.algorithm == "RRT"
        assert isinstance(result.success, bool)
        assert isinstance(result.planning_time, float)
        assert isinstance(result.nodes_expanded, int)


class TestSafetyLimits:
    """Test cases for SafetyLimits class."""
    
    def test_velocity_limits(self):
        """Test velocity limit checking."""
        safety = SafetyLimits(max_velocity=1.0)
        
        assert safety.check_velocity_limit(0.5)
        assert safety.check_velocity_limit(1.0)
        assert not safety.check_velocity_limit(1.5)
        assert not safety.check_velocity_limit(-1.5)
    
    def test_acceleration_limits(self):
        """Test acceleration limit checking."""
        safety = SafetyLimits(max_acceleration=2.0)
        
        assert safety.check_acceleration_limit(1.0)
        assert safety.check_acceleration_limit(2.0)
        assert not safety.check_acceleration_limit(3.0)
    
    def test_emergency_stop(self):
        """Test emergency stop distance checking."""
        safety = SafetyLimits(emergency_stop_distance=0.5)
        
        assert not safety.emergency_stop_required(1.0)
        assert not safety.emergency_stop_required(0.5)
        assert safety.emergency_stop_required(0.3)


class TestIntegration:
    """Integration tests."""
    
    def test_planner_comparison(self):
        """Test comparing different planners on same problem."""
        env = GridEnvironment(width=5, height=5, obstacles=[(2, 2)])
        
        planners = {
            'BFS': BFSPlanner(env),
            'A*': AStarPlanner(env)
        }
        
        results = {}
        for name, planner in planners.items():
            result = planner.plan(Position(0, 0), Position(4, 4))
            results[name] = result
        
        # Both should succeed on this simple case
        assert results['BFS'].success
        assert results['A*'].success
        
        # Both should find paths
        assert len(results['BFS'].path) > 0
        assert len(results['A*'].path) > 0
    
    def test_environment_visualization(self):
        """Test environment visualization."""
        env = GridEnvironment(width=3, height=3, obstacles=[(1, 1)])
        
        # Test visualization without path
        vis_grid = env.visualize()
        assert vis_grid.shape == (3, 3)
        
        # Test visualization with path
        path = [Position(0, 0), Position(1, 0), Position(2, 0)]
        vis_grid_with_path = env.visualize(path)
        assert vis_grid_with_path.shape == (3, 3)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
