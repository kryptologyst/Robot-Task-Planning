"""Advanced path planning algorithms implementation."""

from __future__ import annotations

import time
import heapq
import random
from typing import List, Tuple, Optional, Dict, Any, Set
from collections import deque
import numpy as np

from .core import Planner, PlanningResult, Position, Environment


class BFSPlanner(Planner):
    """Breadth-First Search planner for optimal pathfinding in unweighted graphs."""
    
    def plan(
        self,
        start: Position,
        goal: Position,
        **kwargs: Any
    ) -> PlanningResult:
        """Plan a path using BFS algorithm."""
        start_time = time.time()
        self.validate_inputs(start, goal)
        
        if start == goal:
            return PlanningResult(
                success=True,
                path=[start],
                cost=0.0,
                planning_time=time.time() - start_time,
                nodes_expanded=0,
                algorithm="BFS"
            )
        
        # BFS implementation
        queue = deque([(start, [start])])
        visited: Set[Position] = {start}
        nodes_expanded = 0
        
        while queue:
            current_pos, path = queue.popleft()
            nodes_expanded += 1
            
            # Check if goal reached
            if current_pos == goal:
                cost = sum(
                    self.env.get_cost(path[i], path[i+1])
                    for i in range(len(path) - 1)
                )
                return PlanningResult(
                    success=True,
                    path=path,
                    cost=cost,
                    planning_time=time.time() - start_time,
                    nodes_expanded=nodes_expanded,
                    algorithm="BFS"
                )
            
            # Explore neighbors
            for neighbor in self.env.get_neighbors(current_pos):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        # No path found
        return PlanningResult(
            success=False,
            path=[],
            cost=float('inf'),
            planning_time=time.time() - start_time,
            nodes_expanded=nodes_expanded,
            algorithm="BFS"
        )


class AStarPlanner(Planner):
    """A* planner for optimal pathfinding with heuristics."""
    
    def __init__(self, environment: Environment, heuristic_weight: float = 1.0) -> None:
        """Initialize A* planner.
        
        Args:
            environment: Planning environment
            heuristic_weight: Weight for heuristic function (1.0 = optimal)
        """
        super().__init__(environment)
        self.heuristic_weight = heuristic_weight
    
    def _heuristic(self, pos: Position, goal: Position) -> float:
        """Calculate heuristic cost (Euclidean distance)."""
        return pos.distance_to(goal) * self.heuristic_weight
    
    def plan(
        self,
        start: Position,
        goal: Position,
        **kwargs: Any
    ) -> PlanningResult:
        """Plan a path using A* algorithm."""
        start_time = time.time()
        self.validate_inputs(start, goal)
        
        if start == goal:
            return PlanningResult(
                success=True,
                path=[start],
                cost=0.0,
                planning_time=time.time() - start_time,
                nodes_expanded=0,
                algorithm="A*"
            )
        
        # A* implementation
        open_set = [(0, start)]
        came_from: Dict[Position, Position] = {}
        g_score: Dict[Position, float] = {start: 0}
        f_score: Dict[Position, float] = {start: self._heuristic(start, goal)}
        nodes_expanded = 0
        
        while open_set:
            current_f, current = heapq.heappop(open_set)
            nodes_expanded += 1
            
            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                
                cost = g_score[goal]
                return PlanningResult(
                    success=True,
                    path=path,
                    cost=cost,
                    planning_time=time.time() - start_time,
                    nodes_expanded=nodes_expanded,
                    algorithm="A*"
                )
            
            for neighbor in self.env.get_neighbors(current):
                tentative_g = g_score[current] + self.env.get_cost(current, neighbor)
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    
                    # Add to open set if not already there
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        # No path found
        return PlanningResult(
            success=False,
            path=[],
            cost=float('inf'),
            planning_time=time.time() - start_time,
            nodes_expanded=nodes_expanded,
            algorithm="A*"
        )


class RRTPlanner(Planner):
    """Rapidly-exploring Random Tree planner for continuous spaces."""
    
    def __init__(
        self,
        environment: Environment,
        max_iterations: int = 1000,
        step_size: float = 1.0,
        goal_tolerance: float = 0.5
    ) -> None:
        """Initialize RRT planner.
        
        Args:
            environment: Planning environment
            max_iterations: Maximum number of iterations
            step_size: Step size for tree expansion
            goal_tolerance: Tolerance for reaching goal
        """
        super().__init__(environment)
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_tolerance = goal_tolerance
    
    def _random_position(self) -> Position:
        """Generate a random position in the environment."""
        if hasattr(self.env, 'width') and hasattr(self.env, 'height'):
            # Grid environment
            x = random.randint(0, self.env.width - 1)
            y = random.randint(0, self.env.height - 1)
            return Position(x, y)
        else:
            # Continuous environment - simplified for now
            return Position(0, 0)
    
    def _nearest_vertex(self, tree: Dict[Position, Position], target: Position) -> Position:
        """Find the nearest vertex in the tree to the target."""
        min_distance = float('inf')
        nearest = None
        
        for vertex in tree.keys():
            distance = vertex.distance_to(target)
            if distance < min_distance:
                min_distance = distance
                nearest = vertex
        
        return nearest
    
    def _steer(self, from_pos: Position, to_pos: Position) -> Position:
        """Steer from one position towards another."""
        distance = from_pos.distance_to(to_pos)
        if distance <= self.step_size:
            return to_pos
        
        # Interpolate
        ratio = self.step_size / distance
        new_x = int(from_pos.x + ratio * (to_pos.x - from_pos.x))
        new_y = int(from_pos.y + ratio * (to_pos.y - from_pos.y))
        
        return Position(new_x, new_y)
    
    def plan(
        self,
        start: Position,
        goal: Position,
        **kwargs: Any
    ) -> PlanningResult:
        """Plan a path using RRT algorithm."""
        start_time = time.time()
        self.validate_inputs(start, goal)
        
        if start == goal:
            return PlanningResult(
                success=True,
                path=[start],
                cost=0.0,
                planning_time=time.time() - start_time,
                nodes_expanded=0,
                algorithm="RRT"
            )
        
        # RRT implementation
        tree: Dict[Position, Position] = {start: start}  # child -> parent
        nodes_expanded = 0
        
        for _ in range(self.max_iterations):
            # Generate random position
            if random.random() < 0.1:  # 10% chance to sample goal
                random_pos = goal
            else:
                random_pos = self._random_position()
                while not self.env.is_valid_position(random_pos):
                    random_pos = self._random_position()
            
            # Find nearest vertex
            nearest = self._nearest_vertex(tree, random_pos)
            
            # Steer towards random position
            new_pos = self._steer(nearest, random_pos)
            
            if self.env.is_valid_position(new_pos):
                tree[new_pos] = nearest
                nodes_expanded += 1
                
                # Check if goal reached
                if new_pos.distance_to(goal) <= self.goal_tolerance:
                    # Reconstruct path
                    path = []
                    current = new_pos
                    while current != start:
                        path.append(current)
                        current = tree[current]
                    path.append(start)
                    path.reverse()
                    
                    # Calculate cost
                    cost = sum(
                        self.env.get_cost(path[i], path[i+1])
                        for i in range(len(path) - 1)
                    )
                    
                    return PlanningResult(
                        success=True,
                        path=path,
                        cost=cost,
                        planning_time=time.time() - start_time,
                        nodes_expanded=nodes_expanded,
                        algorithm="RRT"
                    )
        
        # No path found
        return PlanningResult(
            success=False,
            path=[],
            cost=float('inf'),
            planning_time=time.time() - start_time,
            nodes_expanded=nodes_expanded,
            algorithm="RRT"
        )


class RRTStarPlanner(RRTPlanner):
    """RRT* planner for asymptotically optimal pathfinding."""
    
    def __init__(
        self,
        environment: Environment,
        max_iterations: int = 1000,
        step_size: float = 1.0,
        goal_tolerance: float = 0.5,
        rewire_radius: float = 2.0
    ) -> None:
        """Initialize RRT* planner.
        
        Args:
            environment: Planning environment
            max_iterations: Maximum number of iterations
            step_size: Step size for tree expansion
            goal_tolerance: Tolerance for reaching goal
            rewire_radius: Radius for rewiring connections
        """
        super().__init__(environment, max_iterations, step_size, goal_tolerance)
        self.rewire_radius = rewire_radius
    
    def _near_vertices(self, tree: Dict[Position, Position], pos: Position) -> List[Position]:
        """Find vertices within rewire radius."""
        near_vertices = []
        for vertex in tree.keys():
            if vertex.distance_to(pos) <= self.rewire_radius:
                near_vertices.append(vertex)
        return near_vertices
    
    def _choose_parent(self, tree: Dict[Position, Position], near_vertices: List[Position], new_pos: Position) -> Position:
        """Choose the best parent for the new vertex."""
        best_parent = None
        best_cost = float('inf')
        
        for vertex in near_vertices:
            if self.env.is_valid_position(vertex):
                cost = self._get_path_cost(tree, vertex) + self.env.get_cost(vertex, new_pos)
                if cost < best_cost:
                    best_cost = cost
                    best_parent = vertex
        
        return best_parent
    
    def _rewire(self, tree: Dict[Position, Position], near_vertices: List[Position], new_pos: Position) -> None:
        """Rewire the tree to improve path quality."""
        for vertex in near_vertices:
            if vertex != tree[new_pos]:  # Don't rewire parent
                new_cost = self._get_path_cost(tree, new_pos) + self.env.get_cost(new_pos, vertex)
                old_cost = self._get_path_cost(tree, vertex)
                
                if new_cost < old_cost:
                    tree[vertex] = new_pos
    
    def _get_path_cost(self, tree: Dict[Position, Position], vertex: Position) -> float:
        """Calculate the cost of the path from root to vertex."""
        cost = 0.0
        current = vertex
        
        while current in tree and tree[current] != current:
            parent = tree[current]
            cost += self.env.get_cost(parent, current)
            current = parent
        
        return cost
    
    def plan(
        self,
        start: Position,
        goal: Position,
        **kwargs: Any
    ) -> PlanningResult:
        """Plan a path using RRT* algorithm."""
        start_time = time.time()
        self.validate_inputs(start, goal)
        
        if start == goal:
            return PlanningResult(
                success=True,
                path=[start],
                cost=0.0,
                planning_time=time.time() - start_time,
                nodes_expanded=0,
                algorithm="RRT*"
            )
        
        # RRT* implementation
        tree: Dict[Position, Position] = {start: start}
        nodes_expanded = 0
        
        for _ in range(self.max_iterations):
            # Generate random position
            if random.random() < 0.1:  # 10% chance to sample goal
                random_pos = goal
            else:
                random_pos = self._random_position()
                while not self.env.is_valid_position(random_pos):
                    random_pos = self._random_position()
            
            # Find nearest vertex
            nearest = self._nearest_vertex(tree, random_pos)
            
            # Steer towards random position
            new_pos = self._steer(nearest, random_pos)
            
            if self.env.is_valid_position(new_pos):
                # Find near vertices
                near_vertices = self._near_vertices(tree, new_pos)
                
                # Choose best parent
                best_parent = self._choose_parent(tree, near_vertices, new_pos)
                if best_parent is not None:
                    tree[new_pos] = best_parent
                    
                    # Rewire the tree
                    self._rewire(tree, near_vertices, new_pos)
                    
                    nodes_expanded += 1
                    
                    # Check if goal reached
                    if new_pos.distance_to(goal) <= self.goal_tolerance:
                        # Reconstruct path
                        path = []
                        current = new_pos
                        while current != start:
                            path.append(current)
                            current = tree[current]
                        path.append(start)
                        path.reverse()
                        
                        # Calculate cost
                        cost = self._get_path_cost(tree, new_pos)
                        
                        return PlanningResult(
                            success=True,
                            path=path,
                            cost=cost,
                            planning_time=time.time() - start_time,
                            nodes_expanded=nodes_expanded,
                            algorithm="RRT*"
                        )
        
        # No path found
        return PlanningResult(
            success=False,
            path=[],
            cost=float('inf'),
            planning_time=time.time() - start_time,
            nodes_expanded=nodes_expanded,
            algorithm="RRT*"
        )
