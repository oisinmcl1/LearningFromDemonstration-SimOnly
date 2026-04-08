"""
Controller script for MG400 robotic arm in CoppeliaSim using ZMQ Remote API.

Before running this script:
    - Make sure CoppeliaSim is running
    - ZMQ Remote API server should start automatically (no setup needed)
    - Your scene file (mg400_test5_21Feb25_workingV7.ttt)
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import math
import time
import sys


# Connect to CoppeliaSim
print("Connecting to CoppeliaSim...")
client = RemoteAPIClient()
sim = client.require('sim')

# Close any currently loaded scene
try:
    sim.closeScene()
    print("Closed existing scene")
except Exception as e:
    print(f"No scene to close: {e}")

# Load scene
scene_name = './mg400_test5_21Feb25_workingV7.ttt'
# Use absolute path or relative path from where CoppeliaSim is running
scene_path = f'/Users/oisinmcl/Developer/projects/fyp/{scene_name}'

try:
    sim.loadScene(scene_path)
    print("Connected to CoppeliaSim and scene loaded")
except Exception as e:
    print(f"Error loading scene: {e}")
    sys.exit("Could not load scene")


def get_handles():
    """
    Get joint handles for the robotic arm.
    :return:  List of joint handles
    """
    handles = []
    joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "nmjoint1"]
    for joint in joint_names:
        try:
            # Get handle for each joint
            handle = sim.getObject(f'/{joint}')
            handles.append(handle)
        except Exception as e:
            print(f"Error: Unable to get handle for {joint}: {e}")
            # Append -1 to indicate failure
            handles.append(-1)
    return handles


def arm_home_pos(handles):
    """
    Move arm to home position (all joints to 0 degrees).
    :param handles: List of joint handles
    :return: None
    """
    for i in range(len(handles)):
        # Check if handle is valid
        if handles[i] != -1:
            # Set each joint to 0 degrees
            sim.setJointTargetPosition(handles[i], math.radians(0))


def arm_transport_pos(handles):
    """
    Move arm to transport position.
    :param handles: List of joint handles
    :return: None
    """
    sim.setJointTargetPosition(handles[0], math.radians(0)) # Base
    sim.setJointTargetPosition(handles[1], math.radians(0)) # Shoulder
    sim.setJointTargetPosition(handles[2], math.radians(-60)) # Elbow
    sim.setJointTargetPosition(handles[3], math.radians(0)) # Wrist
    sim.setJointTargetPosition(handles[4], math.radians(0)) # Gripper


def set_arm_pos(handles, joint_pos):
    """
    Set arm to specified joint positions.
    :param handles: List of joint handles
    :param joint_pos: List of joint positions in degrees
    :return: None
    """
    sim.setJointTargetPosition(handles[0], math.radians(joint_pos[0])) # Base
    sim.setJointTargetPosition(handles[1], math.radians(joint_pos[1])) # Shoulder
    sim.setJointTargetPosition(handles[2], math.radians(joint_pos[2])) # Elbow
    sim.setJointTargetPosition(handles[3], math.radians(joint_pos[3])) # Wrist
    sim.setJointTargetPosition(handles[4], math.radians(joint_pos[4])) # Gripper


def open_gripper(handles):
    """
    Open the gripper.
    :param handles: List of joint handles
    :return: None
    """
    sim.setJointTargetPosition(handles[4], -0.025) # Open position


def close_gripper(handles):
    """
    Close the gripper.
    :param handles: List of joint handles
    :return: None
    """
    sim.setJointTargetPosition(handles[4], 0) # Closed position


def get_position(name):
    """
    Get the position of a specified object.
    :param name: Name of the object
    :return: Position as a list [X, Y, Z] or None if error
    """
    try:
        object_handle = sim.getObject(f'/{name}')
        position = sim.getObjectPosition(object_handle, sim.handle_world)
        print(f"Position of {name}: X={position[0]:.3f}, Y={position[1]:.3f}, Z={position[2]:.3f}")
        return position
    except Exception as e:
        print(f"Error: Unable to get position for {name}: {e}")
        return None


# Get handles
h = get_handles()

# Check if all handles were retrieved successfully
if any(handle == -1 for handle in h):
    print("Error: One or more joint handles not found!")
    sys.exit()

# Start simulation
sim.startSimulation()
print("Simulation started")

# Wait a moment for simulation to stabilize
time.sleep(2)

# Testing Movements
newPos = [0, -50, -25, 0, 0]
set_arm_pos(h, newPos)
time.sleep(2)
gripper_position = get_position("GripperPos")
if gripper_position:
    print(f"Gripper is currently at: X={gripper_position[0]}, Y={gripper_position[1]}, Z={gripper_position[2]}")

# Move back to home position
newPos = [0, 0, 0, 0, 0]
set_arm_pos(h, newPos)
time.sleep(2)
gripper_position = get_position("GripperPos")
if gripper_position:
    print(f"Gripper is currently at: X={gripper_position[0]}, Y={gripper_position[1]}, Z={gripper_position[2]}")

# Move to another position
newPos = [0, -85, 105, 0, 0]
set_arm_pos(h, newPos)
time.sleep(2)
gripper_position = get_position("GripperPos")
if gripper_position:
    print(f"Gripper is currently at: X={gripper_position[0]}, Y={gripper_position[1]}, Z={gripper_position[2]}")

# Move back to home position
newPos = [0, 0, 0, 0, 0]
set_arm_pos(h, newPos)
time.sleep(5)
gripper_position = get_position("GripperPos")
if gripper_position:
    print(f"Gripper is currently at: X={gripper_position[0]}, Y={gripper_position[1]}, Z={gripper_position[2]}")


# Measure j1 to gripper XY mapping
print("\nJ1 Calibration")
test_angles = [0, 10, 20, 30, -10, -20, -30]
for angle in test_angles:
    set_arm_pos(h, [angle, -50, -25, 0, 0])
    time.sleep(2)
    pos = get_position("GripperPos")
    print(f"j1={angle:4d}° → x={pos[0]:.4f}, y={pos[1]:.4f}")


print('About to stop simulation...')
input('Press ENTER to continue')
sim.stopSimulation()
print('Simulation stopped.')

# Restart simulation
sim.startSimulation()
print('Simulation restarted.')
time.sleep(0.5)

sim.stopSimulation()
print('Done!')
