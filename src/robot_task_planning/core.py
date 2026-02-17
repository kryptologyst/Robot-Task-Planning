"""Core environment and base classes for robot task planning."""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any, Set
from dataclasses import dataclass
from enum import Enum
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CellType(Enum):
    """Types of cells in the grid environment."""
    FREE = 0
    OBSTACLE = 1
    START = 2
    GOAL = 3
    PATH = 4


@dataclass
class Position:
    """Represents a 2D position with type safety."""
    x: int
    y: int
    
    def __add__(self, other: Position) -> Position:
        """Add two positions."""
        return Position(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other: Position) -> Position:
        """Subtract two positions."""
        return Position(self.x - other.x, self.y - other.y)
    
    def __eq__(self, other: object) -> bool:
        """Check equality."""
        if not isinstance(other, Position):
            return False
        return self.x == other.x and self.y == other.y
    
    def __hash__(self) -> int:
        """Make Position hashable."""
        return hash((self.x, self.y))
    
    def __lt__(self, other: Position) -> bool:
        """Less than comparison for heap operations."""
        return (self.x, self.y) < (other.x, other.y)
    
    def __le__(self, other: Position) -> bool:
        """Less than or equal comparison."""
        return (self.x, self.y) <= (other.x, other.y)
    
    def __gt__(self, other: Position) -> bool:
        """Greater than comparison."""
        return (self.x, self.y) > (other.x, other.y)
    
    def __ge__(self, other: Position) -> bool:
        """Greater than or equal comparison."""
        return (self.x, self.y) >= (other.x, other.y)
    
    def distance_to(self, other: Position) -> float:
        """Calculate Euclidean distance to another position."""
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
    
    def manhattan_distance_to(self, other: Position) -> int:
        """Calculate Manhattan distance to another position."""
        return abs(self.x - other.x) + abs(self.y - other.y)


@dataclass
class PlanningResult:
    """Result of a planning operation."""
    success: bool
    path: List[Position]
    cost: float
    planning_time: float
    nodes_expanded: int
    algorithm: str
    
    def __post_init__(self) -> None:
        """Validate the result."""
        if self.success and not self.path:
            raise ValueError("Successful planning must have a path")
        if self.success and self.cost < 0:
            raise ValueError("Cost must be non-negative for successful planning")


class Environment(ABC):
    """Abstract base class for planning environments."""
    
    @abstractmethod
    def is_valid_position(self, pos: Position) -> bool:
        """Check if a position is valid (within bounds and not obstacle)."""
        pass
    
    @abstractmethod
    def get_neighbors(self, pos: Position) -> List[Position]:
        """Get valid neighboring positions."""
        pass
    
    @abstractmethod
    def get_cost(self, from_pos: Position, to_pos: Position) -> float:
        """Get the cost of moving from one position to another."""
        pass


class GridEnvironment(Environment):
    """2D grid-based environment for path planning."""
    
    def __init__(
        self,
        width: int,
        height: int,
        obstacles: Optional[List[Tuple[int, int]]] = None,
        start: Optional[Tuple[int, int]] = None,
        goal: Optional[Tuple[int, int]] = None,
        seed: Optional[int] = None
    ) -> None:
        """Initialize the grid environment.
        
        Args:
            width: Width of the grid
            height: Height of the grid
            obstacles: List of obstacle positions
            start: Starting position
            goal: Goal position
            seed: Random seed for reproducibility
        """
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)
        
        # Set obstacles
        if obstacles:
            for x, y in obstacles:
                if 0 <= x < width and 0 <= y < height:
                    self.grid[y, x] = CellType.OBSTACLE.value
        
        # Set start and goal
        self.start = Position(start[0], start[1]) if start else Position(0, 0)
        self.goal = Position(goal[0], goal[1]) if goal else Position(width-1, height-1)
        
        # Validate start and goal
        if not self.is_valid_position(self.start):
            raise ValueError(f"Invalid start position: {self.start}")
        if not self.is_valid_position(self.goal):
            raise ValueError(f"Invalid goal position: {self.goal}")
        
        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)
            self._add_random_obstacles()
    
    def _add_random_obstacles(self) -> None:
        """Add random obstacles to the environment."""
        num_obstacles = min(10, self.width * self.height // 10)
        for _ in range(num_obstacles):
            x = np.random.randint(0, self.width)
            y = np.random.randint(0, self.height)
            pos = Position(x, y)
            if pos != self.start and pos != self.goal:
                self.grid[y, x] = CellType.OBSTACLE.value
    
    def is_valid_position(self, pos: Position) -> bool:
        """Check if a position is valid."""
        if not (0 <= pos.x < self.width and 0 <= pos.y < self.height):
            return False
        return self.grid[pos.y, pos.x] != CellType.OBSTACLE.value
    
    def get_neighbors(self, pos: Position) -> List[Position]:
        """Get valid neighboring positions (4-connected)."""
        neighbors = []
        directions = [Position(0, 1), Position(0, -1), Position(1, 0), Position(-1, 0)]
        
        for direction in directions:
            neighbor = pos + direction
            if self.is_valid_position(neighbor):
                neighbors.append(neighbor)
        
        return neighbors
    
    def get_cost(self, from_pos: Position, to_pos: Position) -> float:
        """Get the cost of moving between positions."""
        return from_pos.distance_to(to_pos)
    
    def get_manhattan_cost(self, from_pos: Position, to_pos: Position) -> float:
        """Get Manhattan distance cost."""
        return float(from_pos.manhattan_distance_to(to_pos))
    
    def visualize(self, path: Optional[List[Position]] = None) -> np.ndarray:
        """Create a visualization of the environment."""
        vis_grid = self.grid.copy()
        
        # Mark start and goal
        vis_grid[self.start.y, self.start.x] = CellType.START.value
        vis_grid[self.goal.y, self.goal.x] = CellType.GOAL.value
        
        # Mark path
        if path:
            for pos in path[1:-1]:  # Skip start and goal
                vis_grid[pos.y, pos.x] = CellType.PATH.value
        
        return vis_grid


class Planner(ABC):
    """Abstract base class for path planners."""
    
    def __init__(self, environment: Environment) -> None:
        """Initialize the planner with an environment."""
        self.env = environment
        self.name = self.__class__.__name__
    
    @abstractmethod
    def plan(
        self,
        start: Position,
        goal: Position,
        **kwargs: Any
    ) -> PlanningResult:
        """Plan a path from start to goal."""
        pass
    
    def validate_inputs(self, start: Position, goal: Position) -> None:
        """Validate input positions."""
        if not self.env.is_valid_position(start):
            raise ValueError(f"Invalid start position: {start}")
        if not self.env.is_valid_position(goal):
            raise ValueError(f"Invalid goal position: {goal}")


class SafetyLimits:
    """Safety limits for robot motion."""
    
    def __init__(
        self,
        max_velocity: float = 1.0,
        max_acceleration: float = 2.0,
        max_jerk: float = 5.0,
        emergency_stop_distance: float = 0.5
    ) -> None:
        """Initialize safety limits."""
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.max_jerk = max_jerk
        self.emergency_stop_distance = emergency_stop_distance
    
    def check_velocity_limit(self, velocity: float) -> bool:
        """Check if velocity is within limits."""
        return abs(velocity) <= self.max_velocity
    
    def check_acceleration_limit(self, acceleration: float) -> bool:
        """Check if acceleration is within limits."""
        return abs(acceleration) <= self.max_acceleration
    
    def emergency_stop_required(self, distance_to_obstacle: float) -> bool:
        """Check if emergency stop is required."""
        return distance_to_obstacle < self.emergency_stop_distance
