"""Visualization and evaluation utilities for robot task planning."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import time
from dataclasses import dataclass
import json

from .core import PlanningResult, Position, GridEnvironment, CellType


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for planning algorithms."""
    success_rate: float
    average_planning_time: float
    average_path_length: float
    average_cost: float
    average_nodes_expanded: float
    path_smoothness: float
    planning_efficiency: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary."""
        return {
            'success_rate': self.success_rate,
            'average_planning_time': self.average_planning_time,
            'average_path_length': self.average_path_length,
            'average_cost': self.average_cost,
            'average_nodes_expanded': self.average_nodes_expanded,
            'path_smoothness': self.path_smoothness,
            'planning_efficiency': self.planning_efficiency
        }


class PlanningEvaluator:
    """Evaluator for comparing planning algorithms."""
    
    def __init__(self, num_trials: int = 100) -> None:
        """Initialize evaluator.
        
        Args:
            num_trials: Number of trials for evaluation
        """
        self.num_trials = num_trials
        self.results: Dict[str, List[PlanningResult]] = {}
    
    def evaluate_planner(
        self,
        planner_name: str,
        planner,
        environment: GridEnvironment,
        start: Position,
        goal: Position
    ) -> EvaluationMetrics:
        """Evaluate a planner on multiple trials."""
        results = []
        
        for trial in range(self.num_trials):
            # Create a new environment with random obstacles for each trial
            if trial > 0:
                env = GridEnvironment(
                    width=environment.width,
                    height=environment.height,
                    seed=trial
                )
                planner.env = env
            
            # Plan path
            result = planner.plan(start, goal)
            results.append(result)
        
        self.results[planner_name] = results
        return self._calculate_metrics(results)
    
    def _calculate_metrics(self, results: List[PlanningResult]) -> EvaluationMetrics:
        """Calculate evaluation metrics from results."""
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            return EvaluationMetrics(
                success_rate=0.0,
                average_planning_time=0.0,
                average_path_length=0.0,
                average_cost=0.0,
                average_nodes_expanded=0.0,
                path_smoothness=0.0,
                planning_efficiency=0.0
            )
        
        success_rate = len(successful_results) / len(results)
        average_planning_time = np.mean([r.planning_time for r in successful_results])
        average_path_length = np.mean([len(r.path) for r in successful_results])
        average_cost = np.mean([r.cost for r in successful_results])
        average_nodes_expanded = np.mean([r.nodes_expanded for r in successful_results])
        
        # Calculate path smoothness (lower is better)
        smoothness_scores = []
        for result in successful_results:
            if len(result.path) > 2:
                angles = []
                for i in range(1, len(result.path) - 1):
                    p1 = result.path[i-1]
                    p2 = result.path[i]
                    p3 = result.path[i+1]
                    
                    # Calculate angle between segments
                    v1 = np.array([p2.x - p1.x, p2.y - p1.y])
                    v2 = np.array([p3.x - p2.x, p3.y - p2.y])
                    
                    if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                        cos_angle = np.clip(cos_angle, -1, 1)
                        angle = np.arccos(cos_angle)
                        angles.append(angle)
                
                if angles:
                    smoothness_scores.append(np.mean(angles))
        
        path_smoothness = np.mean(smoothness_scores) if smoothness_scores else 0.0
        
        # Planning efficiency (success rate / average planning time)
        planning_efficiency = success_rate / max(average_planning_time, 1e-6)
        
        return EvaluationMetrics(
            success_rate=success_rate,
            average_planning_time=average_planning_time,
            average_path_length=average_path_length,
            average_cost=average_cost,
            average_nodes_expanded=average_nodes_expanded,
            path_smoothness=path_smoothness,
            planning_efficiency=planning_efficiency
        )
    
    def generate_leaderboard(self) -> Dict[str, EvaluationMetrics]:
        """Generate a leaderboard of all evaluated planners."""
        leaderboard = {}
        for planner_name, results in self.results.items():
            leaderboard[planner_name] = self._calculate_metrics(results)
        return leaderboard
    
    def save_results(self, filename: str) -> None:
        """Save evaluation results to file."""
        data = {}
        for planner_name, results in self.results.items():
            data[planner_name] = [
                {
                    'success': r.success,
                    'path_length': len(r.path),
                    'cost': r.cost,
                    'planning_time': r.planning_time,
                    'nodes_expanded': r.nodes_expanded,
                    'algorithm': r.algorithm
                }
                for r in results
            ]
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)


class PlanningVisualizer:
    """Visualizer for planning results and environments."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """Initialize visualizer.
        
        Args:
            figsize: Figure size for plots
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def visualize_environment(
        self,
        environment: GridEnvironment,
        path: Optional[List[Position]] = None,
        title: str = "Robot Task Planning Environment"
    ) -> None:
        """Visualize the environment with optional path."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create visualization grid
        vis_grid = environment.visualize(path)
        
        # Create colormap
        colors = ['white', 'black', 'blue', 'green', 'red']
        cmap = plt.cm.colors.ListedColormap(colors)
        
        # Plot grid
        im = ax.imshow(vis_grid, cmap=cmap, origin='upper')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_ticks(range(len(colors)))
        cbar.set_ticklabels(['Free', 'Obstacle', 'Start', 'Goal', 'Path'])
        
        # Add grid lines
        ax.set_xticks(np.arange(-0.5, environment.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, environment.height, 1), minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
        
        # Add labels
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_title(title)
        
        # Add path information
        if path:
            ax.text(0.02, 0.98, f'Path Length: {len(path)}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
    
    def visualize_comparison(
        self,
        results: Dict[str, PlanningResult],
        environment: GridEnvironment
    ) -> None:
        """Visualize comparison of multiple planning results."""
        num_planners = len(results)
        fig, axes = plt.subplots(2, (num_planners + 1) // 2, figsize=(15, 10))
        axes = axes.flatten() if num_planners > 1 else [axes]
        
        for i, (planner_name, result) in enumerate(results.items()):
            ax = axes[i]
            
            # Create visualization grid
            vis_grid = environment.visualize(result.path if result.success else None)
            
            # Create colormap
            colors = ['white', 'black', 'blue', 'green', 'red']
            cmap = plt.cm.colors.ListedColormap(colors)
            
            # Plot grid
            im = ax.imshow(vis_grid, cmap=cmap, origin='upper')
            
            # Add title and info
            status = "Success" if result.success else "Failed"
            ax.set_title(f'{planner_name}\n{status}\nTime: {result.planning_time:.3f}s')
            
            # Add grid lines
            ax.set_xticks(np.arange(-0.5, environment.width, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, environment.height, 1), minor=True)
            ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
        
        # Hide unused subplots
        for i in range(num_planners, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def plot_metrics_comparison(self, leaderboard: Dict[str, EvaluationMetrics]) -> None:
        """Plot comparison of evaluation metrics."""
        metrics = ['success_rate', 'average_planning_time', 'average_path_length', 
                  'average_cost', 'average_nodes_expanded', 'path_smoothness', 'planning_efficiency']
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        planners = list(leaderboard.keys())
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            values = [leaderboard[planner].to_dict()[metric] for planner in planners]
            
            bars = ax.bar(planners, values)
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_ylabel('Value')
            
            # Rotate x-axis labels
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{value:.3f}', ha='center', va='bottom')
        
        # Hide unused subplot
        axes[-1].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def plot_performance_over_time(self, results: Dict[str, List[PlanningResult]]) -> None:
        """Plot performance metrics over time/trials."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Success rate over time
        ax1 = axes[0, 0]
        for planner_name, planner_results in results.items():
            success_rate = []
            for i in range(1, len(planner_results) + 1):
                successful = sum(1 for r in planner_results[:i] if r.success)
                success_rate.append(successful / i)
            ax1.plot(success_rate, label=planner_name)
        ax1.set_title('Success Rate Over Time')
        ax1.set_xlabel('Trial')
        ax1.set_ylabel('Success Rate')
        ax1.legend()
        ax1.grid(True)
        
        # Planning time over time
        ax2 = axes[0, 1]
        for planner_name, planner_results in results.items():
            times = [r.planning_time for r in planner_results if r.success]
            if times:
                ax2.plot(times, label=planner_name, alpha=0.7)
        ax2.set_title('Planning Time Over Time')
        ax2.set_xlabel('Successful Trial')
        ax2.set_ylabel('Planning Time (s)')
        ax2.legend()
        ax2.grid(True)
        
        # Path length over time
        ax3 = axes[1, 0]
        for planner_name, planner_results in results.items():
            lengths = [len(r.path) for r in planner_results if r.success]
            if lengths:
                ax3.plot(lengths, label=planner_name, alpha=0.7)
        ax3.set_title('Path Length Over Time')
        ax3.set_xlabel('Successful Trial')
        ax3.set_ylabel('Path Length')
        ax3.legend()
        ax3.grid(True)
        
        # Nodes expanded over time
        ax4 = axes[1, 1]
        for planner_name, planner_results in results.items():
            nodes = [r.nodes_expanded for r in planner_results if r.success]
            if nodes:
                ax4.plot(nodes, label=planner_name, alpha=0.7)
        ax4.set_title('Nodes Expanded Over Time')
        ax4.set_xlabel('Successful Trial')
        ax4.set_ylabel('Nodes Expanded')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.show()
