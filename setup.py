#!/usr/bin/env python3
"""Setup script for Robot Task Planning system."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version() -> bool:
    """Check if Python version is 3.10+."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"✗ Python 3.10+ required, found {version.major}.{version.minor}")
        return False
    print(f"✓ Python {version.major}.{version.minor} detected")
    return True


def install_dependencies() -> bool:
    """Install Python dependencies."""
    commands = [
        ("pip install -e .", "Installing package in development mode"),
        ("pip install pytest", "Installing pytest for testing"),
        ("pip install black ruff mypy", "Installing development tools"),
    ]
    
    success = True
    for command, description in commands:
        if not run_command(command, description):
            success = False
    
    return success


def setup_ros2() -> bool:
    """Setup ROS 2 environment (if available)."""
    print("\nChecking ROS 2 installation...")
    
    # Check if ROS 2 is available
    ros2_check = subprocess.run("which ros2", shell=True, capture_output=True)
    if ros2_check.returncode != 0:
        print("⚠ ROS 2 not found. Skipping ROS 2 setup.")
        print("  To use ROS 2 features, install ROS 2 Humble or Iron")
        return True
    
    print("✓ ROS 2 found")
    
    # Install ROS 2 dependencies
    ros2_commands = [
        ("sudo apt update", "Updating package lists"),
        ("sudo apt install -y ros-humble-nav2-bringup ros-humble-moveit2", 
         "Installing ROS 2 navigation packages"),
    ]
    
    success = True
    for command, description in ros2_commands:
        if not run_command(command, description):
            success = False
    
    return success


def run_tests() -> bool:
    """Run the test suite."""
    print("\nRunning tests...")
    return run_command("python -m pytest tests/ -v", "Running test suite")


def format_code() -> bool:
    """Format code with black and ruff."""
    print("\nFormatting code...")
    
    commands = [
        ("black src/ tests/ demo.py", "Formatting with black"),
        ("ruff check --fix src/ tests/ demo.py", "Linting with ruff"),
    ]
    
    success = True
    for command, description in commands:
        if not run_command(command, description):
            success = False
    
    return success


def create_directories() -> bool:
    """Create necessary directories."""
    print("\nCreating directories...")
    
    directories = [
        "assets",
        "data",
        "logs",
        "notebooks",
    ]
    
    try:
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
            print(f"✓ Created directory: {directory}")
        return True
    except Exception as e:
        print(f"✗ Failed to create directories: {e}")
        return False


def main() -> None:
    """Main setup function."""
    print("=" * 60)
    print("ROBOT TASK PLANNING - SETUP SCRIPT")
    print("=" * 60)
    print("This script will set up the robot task planning system.")
    print("\nIMPORTANT: This software is for research and educational purposes only.")
    print("Do not use on real robots without expert review and safety measures.")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("✗ Failed to install dependencies")
        sys.exit(1)
    
    # Setup ROS 2 (optional)
    setup_ros2()
    
    # Format code
    if not format_code():
        print("⚠ Code formatting had issues, but continuing...")
    
    # Run tests
    if not run_tests():
        print("⚠ Tests failed, but setup completed")
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run the demo: python demo.py")
    print("2. Check the README.md for detailed usage instructions")
    print("3. Review DISCLAIMER.md for safety information")
    print("\nFor ROS 2 usage:")
    print("1. Source ROS 2: source /opt/ros/humble/setup.bash")
    print("2. Launch demo: ros2 launch robot_task_planning planning_demo.launch.py")
    print("\nHappy planning!")


if __name__ == '__main__':
    main()
