#!/usr/bin/env python3
"""Comprehensive demo script for Robot Task Planning system.

This script demonstrates all the features of the modernized robot task planning system
including multiple planning algorithms, evaluation metrics, and visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any
import time
import random

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

from robot_task_planning import (
    Position,
    GridEnvironment,
    BFSPlanner,
    AStarPlanner,
    RRTPlanner,
    RRTStarPlanner,
    PlanningVisualizer,
    PlanningEvaluator,
    SafetyLimits
)


def create_test_environments() -> List[GridEnvironment]:
    """Create various test environments for evaluation."""
    environments = []
    
    # Environment 1: Simple 10x10 grid with few obstacles
    env1 = GridEnvironment(
        width=10,
        height=10,
        obstacles=[(3, 3), (4, 3), (5, 3), (6, 6), (7, 6)],
        start=(0, 0),
        goal=(9, 9)
    )
    environments.append(env1)
    
    # Environment 2: Larger 20x20 grid with more obstacles
    obstacles2 = [(5, 5), (6, 5), (7, 5), (8, 5), (9, 5),
                  (5, 10), (6, 10), (7, 10), (8, 10), (9, 10),
                  (15, 15), (16, 15), (17, 15), (18, 15)]
    env2 = GridEnvironment(
        width=20,
        height=20,
        obstacles=obstacles2,
        start=(0, 0),
        goal=(19, 19)
    )
    environments.append(env2)
    
    # Environment 3: Complex maze-like environment
    obstacles3 = []
    # Create walls
    for i in range(15):
        obstacles3.extend([(i, 7), (i, 12)])
    for j in range(20):
        obstacles3.extend([(7, j), (12, j)])
    # Remove some gaps for passages
    obstacles3 = [obs for obs in obstacles3 if obs not in [(7, 7), (7, 12), (12, 7), (12, 12)]]
    
    env3 = GridEnvironment(
        width=20,
        height=20,
        obstacles=obstacles3,
        start=(0, 0),
        goal=(19, 19)
    )
    environments.append(env3)
    
    return environments


def demonstrate_planning_algorithms() -> None:
    """Demonstrate different planning algorithms."""
    print("=" * 60)
    print("ROBOT TASK PLANNING - ALGORITHM DEMONSTRATION")
    print("=" * 60)
    
    # Create a test environment
    env = GridEnvironment(
        width=15,
        height=15,
        obstacles=[(5, 5), (6, 5), (7, 5), (8, 5), (9, 5),
                   (5, 10), (6, 10), (7, 10), (8, 10), (9, 10)],
        start=(0, 0),
        goal=(14, 14)
    )
    
    # Initialize planners
    planners = {
        'BFS': BFSPlanner(env),
        'A*': AStarPlanner(env),
        'RRT': RRTPlanner(env, max_iterations=500),
        'RRT*': RRTStarPlanner(env, max_iterations=500)
    }
    
    # Plan paths with each algorithm
    results = {}
    start_pos = Position(0, 0)
    goal_pos = Position(14, 14)
    
    print(f"Planning from {start_pos} to {goal_pos}")
    print("-" * 40)
    
    for name, planner in planners.items():
        print(f"\nRunning {name}...")
        result = planner.plan(start_pos, goal_pos)
        
        if result.success:
            print(f"✓ Success! Path length: {len(result.path)}")
            print(f"  Cost: {result.cost:.2f}")
            print(f"  Planning time: {result.planning_time:.3f}s")
            print(f"  Nodes expanded: {result.nodes_expanded}")
        else:
            print("✗ Failed to find path")
        
        results[name] = result
    
    # Visualize results
    visualizer = PlanningVisualizer()
    visualizer.visualize_comparison(results, env)
    
    return results


def comprehensive_evaluation() -> None:
    """Run comprehensive evaluation of all algorithms."""
    print("\n" + "=" * 60)
    print("COMPREHENSIVE ALGORITHM EVALUATION")
    print("=" * 60)
    
    # Create test environments
    environments = create_test_environments()
    
    # Initialize evaluator
    evaluator = PlanningEvaluator(num_trials=50)
    
    # Test each environment
    for i, env in enumerate(environments):
        print(f"\nEnvironment {i+1}: {env.width}x{env.height} grid")
        print("-" * 40)
        
        # Initialize planners for this environment
        planners = {
            'BFS': BFSPlanner(env),
            'A*': AStarPlanner(env),
            'RRT': RRTPlanner(env, max_iterations=200),
            'RRT*': RRTStarPlanner(env, max_iterations=200)
        }
        
        # Evaluate each planner
        for name, planner in planners.items():
            print(f"Evaluating {name}...")
            metrics = evaluator.evaluate_planner(
                f"{name}_env{i+1}",
                planner,
                env,
                env.start,
                env.goal
            )
            
            print(f"  Success rate: {metrics.success_rate:.2%}")
            print(f"  Avg planning time: {metrics.average_planning_time:.3f}s")
            print(f"  Avg path length: {metrics.average_path_length:.1f}")
            print(f"  Avg cost: {metrics.average_cost:.2f}")
            print(f"  Avg nodes expanded: {metrics.average_nodes_expanded:.0f}")
    
    # Generate leaderboard
    leaderboard = evaluator.generate_leaderboard()
    
    print("\n" + "=" * 60)
    print("LEADERBOARD - OVERALL PERFORMANCE")
    print("=" * 60)
    
    # Sort by success rate and planning efficiency
    sorted_planners = sorted(
        leaderboard.items(),
        key=lambda x: (x[1].success_rate, x[1].planning_efficiency),
        reverse=True
    )
    
    for i, (name, metrics) in enumerate(sorted_planners, 1):
        print(f"{i}. {name}")
        print(f"   Success Rate: {metrics.success_rate:.2%}")
        print(f"   Planning Efficiency: {metrics.planning_efficiency:.3f}")
        print(f"   Avg Planning Time: {metrics.average_planning_time:.3f}s")
        print(f"   Avg Path Length: {metrics.average_path_length:.1f}")
        print()
    
    # Visualize metrics comparison
    visualizer = PlanningVisualizer()
    visualizer.plot_metrics_comparison(leaderboard)
    
    # Plot performance over time
    visualizer.plot_performance_over_time(evaluator.results)
    
    # Save results
    evaluator.save_results('evaluation_results.json')
    print("Evaluation results saved to 'evaluation_results.json'")


def safety_demonstration() -> None:
    """Demonstrate safety features."""
    print("\n" + "=" * 60)
    print("SAFETY FEATURES DEMONSTRATION")
    print("=" * 60)
    
    # Initialize safety limits
    safety = SafetyLimits(
        max_velocity=1.0,
        max_acceleration=2.0,
        max_jerk=5.0,
        emergency_stop_distance=0.5
    )
    
    print("Safety Limits:")
    print(f"  Max velocity: {safety.max_velocity} m/s")
    print(f"  Max acceleration: {safety.max_acceleration} m/s²")
    print(f"  Max jerk: {safety.max_jerk} m/s³")
    print(f"  Emergency stop distance: {safety.emergency_stop_distance} m")
    
    # Test safety checks
    print("\nSafety Checks:")
    test_cases = [
        (0.5, 1.0, 1.0),  # Safe
        (1.5, 1.0, 1.0),  # Velocity too high
        (0.5, 3.0, 1.0),  # Acceleration too high
        (0.5, 1.0, 0.3),  # Too close to obstacle
    ]
    
    for velocity, acceleration, obstacle_distance in test_cases:
        safe = safety.check_velocity_limit(velocity) and \
               safety.check_acceleration_limit(acceleration) and \
               not safety.emergency_stop_required(obstacle_distance)
        
        status = "✓ SAFE" if safe else "✗ UNSAFE"
        print(f"  Velocity: {velocity:.1f}, Accel: {acceleration:.1f}, "
              f"Dist: {obstacle_distance:.1f} -> {status}")


def interactive_demo() -> None:
    """Interactive demonstration allowing user to test different scenarios."""
    print("\n" + "=" * 60)
    print("INTERACTIVE DEMO")
    print("=" * 60)
    
    while True:
        print("\nChoose an option:")
        print("1. Test specific algorithm")
        print("2. Compare algorithms on custom environment")
        print("3. Run safety checks")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            test_specific_algorithm()
        elif choice == '2':
            test_custom_environment()
        elif choice == '3':
            safety_demonstration()
        elif choice == '4':
            print("Exiting demo...")
            break
        else:
            print("Invalid choice. Please try again.")


def test_specific_algorithm() -> None:
    """Test a specific algorithm with user input."""
    print("\nAvailable algorithms:")
    algorithms = ['BFS', 'A*', 'RRT', 'RRT*']
    for i, alg in enumerate(algorithms, 1):
        print(f"{i}. {alg}")
    
    try:
        choice = int(input("Select algorithm (1-4): ")) - 1
        if 0 <= choice < len(algorithms):
            algorithm = algorithms[choice]
            
            # Create environment
            env = GridEnvironment(width=10, height=10, seed=123)
            
            # Initialize planner
            planners = {
                'BFS': BFSPlanner(env),
                'A*': AStarPlanner(env),
                'RRT': RRTPlanner(env),
                'RRT*': RRTStarPlanner(env)
            }
            
            planner = planners[algorithm]
            
            # Plan path
            result = planner.plan(env.start, env.goal)
            
            # Display results
            print(f"\n{algorithm} Results:")
            if result.success:
                print(f"✓ Path found! Length: {len(result.path)}")
                print(f"  Cost: {result.cost:.2f}")
                print(f"  Planning time: {result.planning_time:.3f}s")
                print(f"  Nodes expanded: {result.nodes_expanded}")
                
                # Visualize
                visualizer = PlanningVisualizer()
                visualizer.visualize_environment(env, result.path, f"{algorithm} Planning Result")
            else:
                print("✗ No path found")
                
        else:
            print("Invalid algorithm choice.")
            
    except ValueError:
        print("Invalid input. Please enter a number.")


def test_custom_environment() -> None:
    """Test algorithms on a custom environment."""
    print("\nCreating custom environment...")
    
    try:
        width = int(input("Enter grid width (5-20): "))
        height = int(input("Enter grid height (5-20): "))
        
        if not (5 <= width <= 20 and 5 <= height <= 20):
            print("Invalid dimensions. Using default 10x10.")
            width, height = 10, 10
        
        # Create environment with random obstacles
        env = GridEnvironment(width=width, height=height, seed=456)
        
        print(f"Created {width}x{height} environment with random obstacles")
        print(f"Start: {env.start}, Goal: {env.goal}")
        
        # Test all algorithms
        planners = {
            'BFS': BFSPlanner(env),
            'A*': AStarPlanner(env),
            'RRT': RRTPlanner(env, max_iterations=300),
            'RRT*': RRTStarPlanner(env, max_iterations=300)
        }
        
        results = {}
        for name, planner in planners.items():
            result = planner.plan(env.start, env.goal)
            results[name] = result
            
            status = "✓" if result.success else "✗"
            print(f"{status} {name}: {result.planning_time:.3f}s, "
                  f"{len(result.path)} steps, {result.nodes_expanded} nodes")
        
        # Visualize comparison
        visualizer = PlanningVisualizer()
        visualizer.visualize_comparison(results, env)
        
    except ValueError:
        print("Invalid input. Please enter numbers.")


def main() -> None:
    """Main demo function."""
    print("ROBOT TASK PLANNING - COMPREHENSIVE DEMO")
    print("=" * 60)
    print("This demo showcases the modernized robot task planning system")
    print("with advanced algorithms, evaluation metrics, and safety features.")
    print("\nIMPORTANT: This is for research and educational purposes only.")
    print("Do not use on real robots without expert review and safety measures.")
    print("=" * 60)
    
    try:
        # Run demonstrations
        demonstrate_planning_algorithms()
        comprehensive_evaluation()
        safety_demonstration()
        
        # Interactive demo
        interactive_demo()
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demo: {e}")
        print("Please check your installation and try again.")
    
    print("\nDemo completed. Thank you for using Robot Task Planning!")


if __name__ == '__main__':
    main()
