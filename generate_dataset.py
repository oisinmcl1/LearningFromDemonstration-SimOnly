"""
Synthetic Training Dataset Generator for Robotic Pick-and-Place Task

Generates 10,000 (state, action) pairs for supervised learning of a robotic gripper performing pick-and-place operations on a 2D plane.

This includes improved sampling strategies for better action distribution across all 8 action classes.
"""

import numpy as np
import csv
import random
import matplotlib.pyplot as plt
from collections import Counter


# Action definitions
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

# Workspace bounds (metres) — matches real robot coordinate space
X_MIN, X_MAX = 0.1, 0.3
Y_MIN, Y_MAX = -0.15, 0.15

# Distance threshold for alignment — matches align_threshold in interface.py
THRESHOLD = 0.01


def determine_correct_action(state):
    """
    Determine the optimal action given the current state.
    :param state: [object_x, object_y, gripper_x, gripper_y, gripper_z, gripper_open, goal_x, goal_y]
    :return: action index (0-7)
    """
    object_x, object_y = state[0], state[1]
    gripper_x, gripper_y = state[2], state[3]
    gripper_z = state[4]  # 0 is down, 1 is up
    gripper_open = state[5]  # 0 is closed, 1 is open
    goal_x, goal_y = state[6], state[7]

    gripper_up = gripper_z >= 0.5
    gripper_is_open = gripper_open >= 0.5

    # Calculate distances
    dx_to_object = abs(gripper_x - object_x)
    dy_to_object = abs(gripper_y - object_y)
    dx_to_goal = abs(gripper_x - goal_x)
    dy_to_goal = abs(gripper_y - goal_y)

    aligned_with_object_x = dx_to_object <= THRESHOLD
    aligned_with_object_y = dy_to_object <= THRESHOLD
    aligned_with_goal_x = dx_to_goal <= THRESHOLD
    aligned_with_goal_y = dy_to_goal <= THRESHOLD

    # Decision logic based on gripper state

    # Case 1: Gripper is closed and up (carrying object)
    if not gripper_is_open and gripper_up:
        if not aligned_with_goal_x:
            return 0 if gripper_x > goal_x else 1  # left or right
        elif not aligned_with_goal_y:
            return 3 if gripper_y > goal_y else 2  # backward or forward
        else:
            return 4  # aligned with goal, move down

    # Case 2: Gripper is closed and down (at goal, holding object)
    if not gripper_is_open and not gripper_up:
        return 6  # open gripper to release object

    # Case 3: Gripper is open and down
    if gripper_is_open and not gripper_up:
        if aligned_with_object_x and aligned_with_object_y:
            return 7  # above object, close gripper to grasp
        else:
            return 5  # not above object, move up

    # Case 4: Gripper is open and up (searching for object)
    if gripper_is_open and gripper_up:
        if not aligned_with_object_x:
            return 0 if gripper_x > object_x else 1  # left or right
        elif not aligned_with_object_y:
            return 3 if gripper_y > object_y else 2  # backward or forward
        else:
            return 4  # aligned with object, move down

    return 5  # safe default


def generate_state_for_action(target_action):
    """
    Generate a state that will result in the target action.
    This helps balance the dataset across all action classes.
    :param target_action: Target action index (0-7)
    :return: state vector
    """
    object_x = random.uniform(X_MIN, X_MAX)
    object_y = random.uniform(Y_MIN, Y_MAX)
    goal_x   = random.uniform(X_MIN, X_MAX)
    goal_y   = random.uniform(Y_MIN, Y_MAX)

    offset_range = (THRESHOLD + 0.01, 0.1)

    if target_action == 0:  # Move X left (gripper_x > target_x)
        if random.random() < 0.5:
            gripper_x = object_x + random.uniform(*offset_range)
            gripper_y = random.uniform(Y_MIN, Y_MAX)
            gripper_z, gripper_open = 1, 1
        else:
            gripper_x = goal_x + random.uniform(*offset_range)
            gripper_y = random.uniform(Y_MIN, Y_MAX)
            gripper_z, gripper_open = 1, 0

    elif target_action == 1:  # Move X right (gripper_x < target_x)
        if random.random() < 0.5:
            gripper_x = object_x - random.uniform(*offset_range)
            gripper_y = random.uniform(Y_MIN, Y_MAX)
            gripper_z, gripper_open = 1, 1
        else:
            gripper_x = goal_x - random.uniform(*offset_range)
            gripper_y = random.uniform(Y_MIN, Y_MAX)
            gripper_z, gripper_open = 1, 0

    elif target_action == 2:  # Move Y forward (gripper_y < target_y)
        if random.random() < 0.5:
            gripper_x = object_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = object_y - random.uniform(*offset_range)
            gripper_z, gripper_open = 1, 1
        else:
            gripper_x = goal_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = goal_y - random.uniform(*offset_range)
            gripper_z, gripper_open = 1, 0

    elif target_action == 3:  # Move Y backward (gripper_y > target_y)
        if random.random() < 0.5:
            gripper_x = object_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = object_y + random.uniform(*offset_range)
            gripper_z, gripper_open = 1, 1
        else:
            gripper_x = goal_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = goal_y + random.uniform(*offset_range)
            gripper_z, gripper_open = 1, 0

    elif target_action == 4:  # Move down (aligned with target, up)
        if random.random() < 0.5:
            gripper_x = object_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = object_y + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_z, gripper_open = 1, 1
        else:
            gripper_x = goal_x + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_y = goal_y + random.uniform(-THRESHOLD, THRESHOLD)
            gripper_z, gripper_open = 1, 0

    elif target_action == 5:  # Move up (open, down, not above object)
        gripper_x = object_x + random.uniform(*offset_range) * random.choice([-1, 1])
        gripper_y = object_y + random.uniform(*offset_range) * random.choice([-1, 1])
        gripper_z, gripper_open = 0, 1

    elif target_action == 6:  # Gripper open (closed, down)
        gripper_x = random.uniform(X_MIN, X_MAX)
        gripper_y = random.uniform(Y_MIN, Y_MAX)
        gripper_z, gripper_open = 0, 0

    elif target_action == 7:  # Gripper close (open, down, above object)
        gripper_x = object_x + random.uniform(-THRESHOLD, THRESHOLD)
        gripper_y = object_y + random.uniform(-THRESHOLD, THRESHOLD)
        gripper_z, gripper_open = 0, 1

    else:
        gripper_x = random.uniform(X_MIN, X_MAX)
        gripper_y = random.uniform(Y_MIN, Y_MAX)
        gripper_z = random.choice([0, 1])
        gripper_open = random.choice([0, 1])

    gripper_x = np.clip(gripper_x, X_MIN, X_MAX)
    gripper_y = np.clip(gripper_y, Y_MIN, Y_MAX)

    return np.array([object_x, object_y, gripper_x, gripper_y,
                     gripper_z, gripper_open, goal_x, goal_y])


def generate_random_state():
    """
    Generate a completely random state vector.
    :return: state vector
    """
    object_x  = random.uniform(X_MIN, X_MAX)
    object_y  = random.uniform(Y_MIN, Y_MAX)
    gripper_x = random.uniform(X_MIN, X_MAX)
    gripper_y = random.uniform(Y_MIN, Y_MAX)
    gripper_z    = random.choice([0, 1])
    gripper_open = random.choice([0, 1])
    goal_x = random.uniform(X_MIN, X_MAX)
    goal_y = random.uniform(Y_MIN, Y_MAX)

    return np.array([object_x, object_y, gripper_x, gripper_y,
                     gripper_z, gripper_open, goal_x, goal_y])


def generate_edge_case_states(n_samples):
    """
    Generate states that represent edge cases.
    :param n_samples: Number of edge case samples to generate
    :return: List of state vectors
    """
    states = []

    for _ in range(n_samples):
        case_type = random.randint(0, 7)

        object_x = random.uniform(X_MIN, X_MAX)
        object_y = random.uniform(Y_MIN, Y_MAX)
        goal_x   = random.uniform(X_MIN, X_MAX)
        goal_y   = random.uniform(Y_MIN, Y_MAX)

        if case_type == 0:
            # Gripper exactly at threshold distance from object
            angle = random.uniform(0, 2 * np.pi)
            gripper_x = object_x + THRESHOLD * np.cos(angle)
            gripper_y = object_y + THRESHOLD * np.sin(angle)

        elif case_type == 1:
            # Gripper exactly at threshold distance from goal
            angle = random.uniform(0, 2 * np.pi)
            gripper_x = goal_x + THRESHOLD * np.cos(angle)
            gripper_y = goal_y + THRESHOLD * np.sin(angle)

        elif case_type == 2:
            # Gripper at workspace boundary
            gripper_x = random.choice([X_MIN, X_MAX])
            gripper_y = random.choice([Y_MIN, Y_MAX])

        elif case_type == 3:
            # Object and goal at same position
            goal_x = object_x
            goal_y = object_y
            gripper_x = random.uniform(X_MIN, X_MAX)
            gripper_y = random.uniform(Y_MIN, Y_MAX)

        elif case_type == 4:
            # Gripper exactly on object
            gripper_x = object_x
            gripper_y = object_y

        elif case_type == 5:
            # Gripper exactly on goal
            gripper_x = goal_x
            gripper_y = goal_y

        elif case_type == 6:
            # All three positions very close together
            gripper_x = object_x + random.uniform(-0.02, 0.02)
            gripper_y = object_y + random.uniform(-0.02, 0.02)
            goal_x    = object_x + random.uniform(-0.02, 0.02)
            goal_y    = object_y + random.uniform(-0.02, 0.02)

        else:
            # Object/goal at workspace boundaries
            object_x  = random.choice([X_MIN, X_MAX])
            object_y  = random.choice([Y_MIN, Y_MAX])
            goal_x    = random.choice([X_MIN, X_MAX])
            goal_y    = random.choice([Y_MIN, Y_MAX])
            gripper_x = random.uniform(X_MIN, X_MAX)
            gripper_y = random.uniform(Y_MIN, Y_MAX)

        gripper_x = np.clip(gripper_x, X_MIN, X_MAX)
        gripper_y = np.clip(gripper_y, Y_MIN, Y_MAX)

        gripper_z    = random.choice([0, 1])
        gripper_open = random.choice([0, 1])

        state = np.array([object_x, object_y, gripper_x, gripper_y,
                          gripper_z, gripper_open, goal_x, goal_y])
        states.append(state)

    return states


def generate_balanced_dataset(n_samples):
    """
    Generate a balanced dataset with good coverage of all action classes.
    - 40% targeted samples (balanced across actions)
    - 40% random samples
    - 20% edge case samples
    :param n_samples: Total number of samples to generate
    :return: List of (state, action) tuples
    """
    dataset = []

    n_targeted = int(n_samples * 0.4)
    n_random   = int(n_samples * 0.4)
    n_edge     = n_samples - n_targeted - n_random

    samples_per_action = n_targeted // 8
    for action in range(8):
        for _ in range(samples_per_action):
            state = generate_state_for_action(action)
            actual_action = determine_correct_action(state)
            dataset.append((state, actual_action))

    for _ in range(n_random):
        state = generate_random_state()
        action = determine_correct_action(state)
        dataset.append((state, action))

    edge_states = generate_edge_case_states(n_edge)
    for state in edge_states:
        action = determine_correct_action(state)
        dataset.append((state, action))

    random.shuffle(dataset)
    return dataset


def save_dataset_to_csv(dataset, filename):
    """
    Save the dataset to a CSV file.
    :param dataset: List of (state, action) tuples
    :param filename: Output CSV filename
    :return: None
    """
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['object_x', 'object_y', 'gripper_x', 'gripper_y',
                  'gripper_z', 'gripper_open', 'goal_x', 'goal_y', 'action']
        writer.writerow(header)
        for state, action in dataset:
            writer.writerow(list(state) + [action])

    print(f"Dataset saved to {filename}")


def analyse_dataset(dataset):
    """
    Analyze and print statistics about the dataset.
    Produce graphs of data.
    :param dataset: List of (state, action) tuples
    :return: None
    """
    actions = [action for _, action in dataset]
    states  = np.array([state for state, _ in dataset])
    action_counts = Counter(actions)

    print(f"\nTotal samples: {len(dataset)}")
    print("\nAction Distribution:")
    for i in range(8):
        count = action_counts[i]
        pct = (count / len(dataset)) * 100
        print(f"    {i}: {ACTIONS[i]} - {count} ({pct:.1f}%)")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Dataset Analysis', fontsize=16, fontweight='bold')

    action_ids = list(range(8))
    counts = [action_counts[i] for i in action_ids]
    ax1.bar(action_ids, counts, color='blue', edgecolor='black')
    ax1.set_xlabel('Action')
    ax1.set_ylabel('Count')
    ax1.set_title('Action Distribution')
    ax1.set_xticks(action_ids)
    for i, count in enumerate(counts):
        pct = (count / len(dataset)) * 100
        ax1.text(i, count, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

    up   = np.sum(states[:, 4] >= 0.5)
    down = len(dataset) - up
    ax2.pie([up, down], labels=['Up', 'Down'], autopct='%1.1f%%',
            colors=['lightblue', 'tomato'], startangle=90)
    ax2.set_title('Gripper Z Position')

    combos = {
        'Open & Up':     np.sum((states[:, 4] >= 0.5) & (states[:, 5] >= 0.5)),
        'Open & Down':   np.sum((states[:, 4] < 0.5)  & (states[:, 5] >= 0.5)),
        'Closed & Up':   np.sum((states[:, 4] >= 0.5) & (states[:, 5] < 0.5)),
        'Closed & Down': np.sum((states[:, 4] < 0.5)  & (states[:, 5] < 0.5)),
    }
    ax3.pie(combos.values(), labels=combos.keys(), autopct='%1.1f%%',
            colors=['lightgreen', 'yellow', 'orange', 'tomato'], startangle=90)
    ax3.set_title('State Combinations')

    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()


def verify_logic():
    """Verify the action determination logic with test cases."""
    print("\n" + "="*50)
    print("LOGIC VERIFICATION")
    print("="*50)

    test_cases = [
        ("Open, up, not aligned X with object",
         np.array([0.20, 0.00, 0.13, 0.00, 1, 1, 0.27, 0.05]), 1),  # Move right toward object

        ("Open, up, aligned X, not aligned Y with object",
         np.array([0.20, 0.05, 0.20, -0.05, 1, 1, 0.27, 0.10]), 2),  # Move forward toward object

        ("Open, up, aligned with object",
         np.array([0.20, 0.05, 0.20, 0.05, 1, 1, 0.27, 0.10]), 4),  # Move down

        ("Open, down, above object",
         np.array([0.20, 0.05, 0.20, 0.05, 0, 1, 0.27, 0.10]), 7),  # Close gripper

        ("Closed, down (just grasped)",
         np.array([0.20, 0.05, 0.20, 0.05, 0, 0, 0.27, 0.10]), 6),  # Open gripper

        ("Closed, up, not aligned X with goal",
         np.array([0.20, 0.05, 0.20, 0.05, 1, 0, 0.27, 0.10]), 1),  # Move right toward goal

        ("Closed, up, aligned X, not aligned Y with goal",
         np.array([0.20, 0.05, 0.27, 0.05, 1, 0, 0.27, 0.10]), 2),  # Move forward toward goal

        ("Closed, up, aligned with goal",
         np.array([0.20, 0.05, 0.27, 0.10, 1, 0, 0.27, 0.10]), 4),  # Move down

        ("Open, down, not above object (released at goal)",
         np.array([0.20, 0.05, 0.27, 0.10, 0, 1, 0.27, 0.10]), 5),  # Move up
    ]

    all_passed = True
    for desc, state, expected in test_cases:
        actual = determine_correct_action(state)
        status = "<PASS>" if actual == expected else "<FAIL>"
        if actual != expected:
            all_passed = False
        print(f"    {status} {desc}")
        print(f"        Expected: {expected} ({ACTIONS[expected]})")
        print(f"        Actual:   {actual} ({ACTIONS[actual]})")

    print("-"*50)
    print(f"Result: {'All tests passed!' if all_passed else 'Some tests failed!'}")
    print("="*50)


def main():
    """
    Main function to generate dataset and perform analysis.
    :return: Generated dataset
    """
    print("="*50)
    print("SYNTHETIC STATE ACTION DATASET GENERATOR")
    print("="*50)
    print(f"Distance threshold for alignment: {THRESHOLD} metres")
    print(f"Position range: x=[{X_MIN}, {X_MAX}], y=[{Y_MIN}, {Y_MAX}] metres")

    random.seed(42)
    np.random.seed(42)

    verify_logic()

    print("\nGenerating 10,000 training samples...")
    dataset = generate_balanced_dataset(n_samples=10000)

    save_dataset_to_csv(dataset, "state_action_dataset.csv")
    analyse_dataset(dataset)

    print("\n" + "="*50)
    print("Dataset generation complete!")
    print("="*50)

    return dataset


if __name__ == "__main__":
    dataset = main()
