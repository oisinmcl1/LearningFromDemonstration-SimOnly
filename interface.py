"""
Interface script for pick and place action selection.

"""
import joblib
import torch
import torch.nn as nn
import json
import numpy as np
import time
from sim_robot import SimRobot
from real_robot import RealRobot

# Use coppeliasim or physical robot
USE_SIM = True

# Multi-object sequencing (set True to place all objects one by one)
MULTI_OBJECT = True

# CoppeliaSim consts
if MULTI_OBJECT:
    scene_name = './irb140_pick_place_multi.ttt'
else:
    scene_name = './irb140_pick_place.ttt'

scene_path = f'/Users/oisinmcl/Developer/projects/fyp/{scene_name}'

model_path = 'trained_model.pth'
scaler_path = 'scaler.save'

# Robot-specific parameters
if USE_SIM:
    # IRB 140 in CoppeliaSim
    step_size       = 0.05
    z_up            = 0.35
    z_down          = 0.08
    align_threshold = 0.05
else:
    # Physical Dobot MG400 (all in mm)
    step_size       = 10
    z_up            = 0
    z_down          = -98
    align_threshold = 0.01  # metres (used for NN state comparison)

# Episode limits
max_steps = 100
num_episodes = 1

# Actions
ACTIONS = {
    0: "Move X left",
    1: "Move X right",
    2: "Move Y forward",
    3: "Move Y backward",
    4: "Move down",
    5: "Move up",
    6: "Gripper open",
    7: "Gripper close"
}


class NeuralNetwork(nn.Module):
    def __init__(self, hidden_sizes, dropout_rate):
        """
        Initialize the neural network.
        :param hidden_sizes: List of hidden layer sizes
        :param dropout_rate: Dropout rate
        :return: None
        """
        super().__init__()

        input_size = 8
        output_size = 8

        layers = []
        prev = input_size

        # Create hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev = hidden_size
        # Output layer
        layers.append(nn.Linear(prev, output_size))

        # Combine layers, list has to be unpacked
        self.neuralnetwork = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the network.
        :param x: State vector
        :return: Action scores
        """
        return self.neuralnetwork(x)


def load_model():
    """
    Load the trained model and scaler.
    :return: model, scaler
    """
    # Load model configuration
    with open('model_config.json', 'r') as f:
        config = json.load(f)
    hidden_sizes = config['hidden_sizes']
    dropout_rate = config['dropout_rate']
    non_binary_feature_list = config['non_binary_features']

    # Load model with configuration
    loaded_model = NeuralNetwork(hidden_sizes, dropout_rate)
    loaded_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    #loaded_model.load_state_dict(torch.load(model_path))
    loaded_model.eval()

    # Load scaler
    loaded_scaler = joblib.load(scaler_path)
    print("Loaded model and scaler.")

    return loaded_model, loaded_scaler, non_binary_feature_list


def read_state(robot, target_pos=None):
    """
    Build state vect from robot interface
    state = [object_x, object_y, gripper_x, gripper_y, gripper_z, gripper_open, goal_x, goal_y]
    For the real robot, positions come in mm and are converted to metres for the NN.
    For sim, positions are already in metres.
    :param robot: Robot interface
    :return: state vector (metres)
    """
    obj_pos = target_pos if target_pos is not None else robot.get_object_position()
    gripper_pos = robot.get_gripper_position()
    goal_pos = robot.get_goal_position()
    gripper_open = robot.get_gripper_state()

    if USE_SIM:
        obj_x, obj_y = obj_pos[0], obj_pos[1]
        grip_x, grip_y, grip_z_raw = gripper_pos[0], gripper_pos[1], gripper_pos[2]
        goal_x, goal_y = goal_pos[0], goal_pos[1]
    else:
        # Real robot returns mm, convert to metres for NN
        obj_x = obj_pos[0] / 1000
        obj_y = obj_pos[1] / 1000
        grip_x = gripper_pos[0] / 1000
        grip_y = gripper_pos[1] / 1000
        grip_z_raw = gripper_pos[2] / 1000
        goal_x = goal_pos[0] / 1000
        goal_y = goal_pos[1] / 1000

    # Gripper z, 1 = up, 0 = down
    z_mid = (z_up + z_down) / 2
    if gripper_pos[2] > z_mid:
        gripper_z = 1.0
    else:
        gripper_z = 0.0

    # Gripper open, 1 = open, 0 = closed
    if gripper_open:
        gripper_open = 1.0
    else:
        gripper_open = 0.0


    # Build state
    state = [
        obj_x, obj_y,
        grip_x, grip_y,
        gripper_z, gripper_open,
        goal_x, goal_y
    ]

    return state


def scale_state(state, loaded_scaler, non_binary_feature):
    """
    Scale the state using the loaded scaler.
    :param state: vector
    :param loaded_scaler: scaler object
    :param non_binary_feature: list of indices of non-binary features
    :return: scaled state 2D array
    """
    # Transfer into numpy array and make 2D for scaler
    numpy_state = np.array(state)
    state_2d = numpy_state.reshape(1, -1) # Reshape to (1, num_features)

    # Scale only non-binary features
    state_2d[:, non_binary_feature] = loaded_scaler.transform(state_2d[:, non_binary_feature])
    return state_2d


def select_action(robot, action):
    """
    Execute the selected action on the robot.
    :param robot: Robot interface
    :param action: chosen action index
    :return: None
    """
    x, y, z = robot.get_gripper_position()

    if action == 0: # Move X left
        robot.move_gripper(x - step_size, y, z)
    elif action == 1: # Move X right
        robot.move_gripper(x + step_size, y, z)
    elif action == 2: # Move Y forward
        robot.move_gripper(x, y + step_size, z)
    elif action == 3: # Move Y backward
        robot.move_gripper(x, y - step_size, z)
    elif action == 4: # Move down
        robot.move_gripper(x, y, z_down)
    elif action == 5: # Move up
        robot.move_gripper(x, y, z_up)
    elif action == 6: # Gripper open
        robot.set_gripper_state(True)
    elif action == 7: # Gripper close
        robot.set_gripper_state(False)

        # Auto-lift after grasping so the model sees "closed + up"
        # (the training data's Case 1) instead of "closed + down"
        # (Case 2, which triggers immediate release)
        robot.wait_for_motion_completion()

        robot.sync_object_with_gripper(align_threshold)

        robot.move_gripper(x, y, z_up)

    # Wait for action to complete
    robot.wait_for_motion_completion()


def check_success(robot):
    """
    Check if the object is at the goal position.
    For sim, positions are in metres. For real robot, positions are in mm and converted to metres for comparison.
    :param robot: Robot interface
    :return: True if successful, False otherwise
    """
    obj_pos = robot.get_object_position()
    goal_pos = robot.get_goal_position()

    if USE_SIM:
        dx = obj_pos[0] - goal_pos[0]
        dy = obj_pos[1] - goal_pos[1]
    else:
        # Real robot returns mm, convert to metres for threshold comparison
        dx = obj_pos[0]/1000 - goal_pos[0]/1000
        dy = obj_pos[1]/1000 - goal_pos[1]/1000

    distance = np.sqrt(dx ** 2 + dy ** 2)
    return distance < align_threshold


def predict_action(state, model):
    """
    Predict the best action using the model.
    :param state: vector
    :param model: neural network model
    :return: action index
    """
    with torch.no_grad():
        tensor = torch.FloatTensor(state) # Convert to tensor
        output = model(tensor) # Pass through model
        action = torch.argmax(output).item() # Get index of highest score
    return action


def run_episode(robot, loaded_model, loaded_scaler, non_binary_feature, num_episodes_run):
    """
    Run a single episode of pick and place.

    :param robot: Robot interface
    :param loaded_model: neural network model
    :param loaded_scaler: scaler object
    :param non_binary_feature: list of indices of non-binary features
    :param num_episodes_run: current episode number
    :return: success or not and number of steps taken
    """
    for i in range(max_steps):
        # Read state
        state = read_state(robot)
        # print("\n\n\nSTATE:", state)
        state = scale_state(state, loaded_scaler, non_binary_feature)

        # Predict action
        action = predict_action(state, loaded_model)
        print(f"Step {i+1}, Episode {num_episodes_run+1}: Predicted action - {ACTIONS[action]}")

        # Execute action
        select_action(robot, action)

        # If using sim, manually sync obj and gripper for carrying
        if USE_SIM:
            robot.sync_object_with_gripper(align_threshold)

        # Check for success
        if USE_SIM:
            if check_success(robot):
                print(f"Episode {num_episodes_run+1} successful in {i+1} steps!")

                # Visual feedback: show the place sequence before returning
                x, y, _ = robot.get_gripper_position()
                robot.move_gripper(x, y, z_down)
                robot.wait_for_motion_completion()
                robot.set_gripper_state(True)
                robot.sync_object_with_gripper(align_threshold)
                time.sleep(0.5)
                robot.move_gripper(x, y, z_up)
                robot.wait_for_motion_completion()
                time.sleep(1.0)

                return True, i+1
        else:
            # Real robot: only check after gripper open (action 6)
            # Move arm out of the way so camera can see the object
            if action == 6:
                robot.move_gripper(250, 250, 50)
                time.sleep(1)
                robot.reset()
                time.sleep(1)
                if check_success(robot):
                    print(f"Episode {num_episodes_run+1} successful in {i+1} steps!")
                    return True, i+1

    print(f"Episode {num_episodes_run+1} failed after {max_steps} steps :(")
    return False, max_steps


def select_next_target(gripper_pos, object_positions, placed_indices):
    """
    Return the index of the nearest unplaced object to the gripper (greedy nearest-first).
    :param gripper_pos: [x, y, z] current gripper position
    :param object_positions: list of [x, y, z] positions for all objects
    :param placed_indices: set of already-placed object indices
    :return: index of nearest unplaced object, or None if all placed
    """
    best_idx = None
    best_dist = float('inf')
    for i, pos in enumerate(object_positions):
        if i in placed_indices:
            continue
        dist = np.sqrt((gripper_pos[0] - pos[0]) ** 2 + (gripper_pos[1] - pos[1]) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


def run_multi_episode(robot, loaded_model, loaded_scaler, non_binary_feature, num_episodes_run):
    """
    Run a single multi-object episode: pick and place each object in nearest-first order.

    :param robot: Robot interface
    :param loaded_model: neural network model
    :param loaded_scaler: scaler object
    :param non_binary_feature: list of indices of non-binary features
    :param num_episodes_run: current episode number (0-indexed)
    :return: (success, total_steps)
    """
    object_positions = robot.get_all_object_positions()
    placed_indices = set()
    total_steps = 0
    num_objects = len(object_positions)

    print(f"Episode {num_episodes_run+1}: {num_objects} objects to place.")

    while total_steps < max_steps:
        gripper_pos = robot.get_gripper_position()
        target_idx = select_next_target(gripper_pos, object_positions, placed_indices)

        if target_idx is None:
            print(f"Episode {num_episodes_run+1}: all {num_objects} objects placed in {total_steps} steps!")
            return True, total_steps

        target_pos = object_positions[target_idx]
        print(f"Episode {num_episodes_run+1}: targeting object {target_idx} at {target_pos[:2]}")

        # Run pick-place loop for this target
        for i in range(max_steps - total_steps):
            state = read_state(robot, target_pos=target_pos)
            state = scale_state(state, loaded_scaler, non_binary_feature)

            action = predict_action(state, loaded_model)
            print(f"  Step {total_steps+1} (obj {target_idx}): {ACTIONS[action]}")

            if action in (4, 5):  # Move down or Move up
                gp = robot.get_gripper_position()
                # print(f"DEBUG: gripper=({gp[0]:.4f}, {gp[1]:.4f}, {gp[2]:.4f}) target=({target_pos[0]:.4f}, {target_pos[1]:.4f})")

            select_action(robot, action)
            total_steps += 1

            if USE_SIM:
                robot.sync_object_with_gripper(align_threshold)

            # Refresh target position in case it was carried by the gripper
            object_positions = robot.get_all_object_positions()
            target_pos = object_positions[target_idx]

            # Check if this object reached the goal
            goal_pos = robot.get_goal_position()

            if USE_SIM:
                # Sim: check every step via distance
                dist = np.sqrt((target_pos[0] - goal_pos[0]) ** 2 + (target_pos[1] - goal_pos[1]) ** 2)
                if dist < align_threshold:
                    print(f"  Object {target_idx} placed in {total_steps} total steps.")
                    x, y, _ = robot.get_gripper_position()
                    robot.move_gripper(x, y, z_down)
                    robot.wait_for_motion_completion()
                    robot.set_gripper_state(True)
                    robot.sync_object_with_gripper(align_threshold)
                    time.sleep(0.5)
                    robot.move_gripper(x, y, z_up)
                    robot.wait_for_motion_completion()
                    time.sleep(1.0)
                    placed_indices.add(target_idx)
                    break
            else:
                # Real robot: only check after gripper open so camera isn't blocked
                if action == 6:
                    robot.move_gripper(250, 250, 50)
                    time.sleep(1)
                    object_positions = robot.get_all_object_positions()
                    target_pos = object_positions[target_idx]
                    dist = np.sqrt((target_pos[0] / 1000 - goal_pos[0] / 1000) ** 2 + (target_pos[1] / 1000 - goal_pos[1] / 1000) ** 2)
                    if dist < align_threshold:
                        print(f"  Object {target_idx} placed in {total_steps} total steps.")
                        placed_indices.add(target_idx)
                        break

        else:
            # Ran out of steps mid-object
            break

    print(f"Episode {num_episodes_run+1} failed: only placed {len(placed_indices)}/{num_objects} objects in {max_steps} steps.")
    return False, total_steps


def main():
    """
    Main function to run the pick and place episodes.
    :return: None
    """
    model, scaler, non_binary_features = load_model()

    if USE_SIM:
        print("Using CoppeliaSim...")
        robot = SimRobot()
        robot.connect(scene_path)
    else:
        print("Using physical robot...")
        robot = RealRobot()
        #robot.connect(ip="192.168.2.7", pi_ip="192.168.0.125", port=5000) # 10.88.191.37
        robot.connect(ip="192.168.2.6", pi_ip="10.88.191.37", port=5000)  # 10.88.191.37

    robot.start()

    try:
        # Run episodes
        results = []
        for episode in range(num_episodes):
            # Run episode and store results
            if MULTI_OBJECT:
                sucess, steps = run_multi_episode(robot, model, scaler, non_binary_features, episode)
            else:
                sucess, steps = run_episode(robot, model, scaler, non_binary_features, episode)
            results.append((sucess, steps))

            # Reset robot for next episode if not last episode
            if episode < num_episodes - 1:
                print("Resetting for next episode...")
                robot.reset()

        print("\nAll episodes completed. Results:")
        for i, (success, steps) in enumerate(results):
            print(f"Episode {i+1}: {'Success' if success else 'Failure'}, Steps taken: {steps}")

        print("Mean steps to success (successful episodes only):", np.mean([steps for success, steps in results if success]))
        print("Success rate:", np.mean([success for success, steps in results]) * 100, "%")

    except Exception as e:
        print(e)

    finally:
        robot.stop()
        robot.disconnect()
        print("\nDone")


if __name__ == "__main__":
    main()
