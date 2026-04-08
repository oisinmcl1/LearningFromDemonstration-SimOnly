"""
Voice Controller: Human-in-the-loop control for pick-and-place via voice commands + LLM.

Supports four command types:
    - Single pick-and-place by colour:  "pick up the red block and put it on the blue marker"
    - Multi-object by colour:           "move all the green blocks to the goal"
    - Relative placement:               "put the red block next to the blue one"
    - Sorting:                          "sort the blocks by colour, red on the left, blue on the right"
"""

import json
import os
import socket
import time
import numpy as np
import math
import pyttsx3
import speech_recognition as sr
from google import genai
from google.genai import types
from interface import (read_state, scale_state, predict_action, select_action,
                       check_success, z_down, max_steps, ACTIONS, align_threshold,
                       load_model, scene_path)
from sim_robot import SimRobot
from real_robot import RealRobot

USE_TEXT_INPUT = True
USE_SIM_MODE = True

PI_IP = '192.168.0.125'
REAL_ROBOT_IP = '192.168.2.7'
PI_SERVER_PORT = 5000

SORT_DESTINATIONS_REAL = {
    'left':   [150, -100],
    'right':  [150,  100],
    'front':  [250,    0],
    'back':   [100,    0],
    'center': [200,    0],
}

SORT_DESTINATIONS_SIM = {
    'left':   [0.40, -0.10],
    'right':  [0.40,  0.10],
    'front':  [0.45,  0.00],
    'back':   [0.35,  0.00],
    'center': [0.40,  0.00],
}

if USE_SIM_MODE:
    RELATIVE_OFFSET = 0.01  # metres
else:
    RELATIVE_OFFSET = 50    # mm


def say(text):
    """
    Speak text aloud via pyttsx3 and print to console.
    Re-initialises the engine each call to avoid the runAndWait() hang bug.
    :param text: String to speak.
    :return: None
    """
    print(f"[Robot] {text}")
    engine = pyttsx3.init()
    engine.setProperty('rate', 170)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def describe_task(task):
    """
    Convert a parsed LLM task dict into a natural spoken sentence.
    :param task: Parsed task dictionary with 'type' key.
    :return: Human-readable description string.
    """
    t = task.get('type')
    if t == 'single':
        place = task.get('place', 'goal')
        return f"Okay, picking up the {task['pick_colour']} block and placing it at the {place}."
    elif t == 'multi':
        place = task.get('place', 'goal')
        return f"Okay, moving all {task['pick_colour']} blocks to the {place}."
    elif t == 'relative':
        relation = task.get('relation', 'next_to').replace('_', ' ')
        return f"Okay, placing the {task['pick_colour']} block {relation} the {task['reference_colour']} block."
    elif t == 'sort':
        parts = [f"{g['colour']} to the {g['destination']}" for g in task.get('groups', [])]
        return f"Okay, sorting: {', '.join(parts)}."
    return "I didn't understand that command."


SYSTEM_PROMPT = """
You are a robot command parser. The user gives voice commands to a robotic arm that can pick and place coloured objects.

Available colours the robot can detect: red, green, blue, yellow.

Parse the command into ONE of these JSON formats. Return ONLY valid JSON, no markdown, no explanation.

1. SINGLE pick-and-place (one object to a location):
{"type": "single", "pick_colour": "red", "place": "goal"}
- "place" can be: "goal" (the fixed goal position), a direction ("left", "right", "front", "back", "center"), or a colour name (place near that coloured object)

2. MULTI pick-and-place (multiple objects of same colour):
{"type": "multi", "pick_colour": "red", "place": "goal"}

3. RELATIVE placement (put one object near another):
{"type": "relative", "pick_colour": "red", "reference_colour": "blue", "relation": "next_to"}
- "relation" can be: "next_to", "left_of", "right_of", "in_front_of", "behind"

4. SORT by colour (multiple objects to different destinations):
{"type": "sort", "groups": [
    {"colour": "red", "destination": "left"},
    {"colour": "blue", "destination": "right"}
]}
- "destination" can be: "left", "right", "front", "back", "center"

If the command is unclear or not a robot instruction, return:
{"type": "unknown", "message": "brief explanation"}

Examples:
- "pick up the red block": {"type": "single", "pick_colour": "red", "place": "goal"}
- "move red to the left": {"type": "single", "pick_colour": "red", "place": "left"}
- "move all green blocks to the goal": {"type": "multi", "pick_colour": "green", "place": "goal"}
- "put red next to blue": {"type": "relative", "pick_colour": "red", "reference_colour": "blue", "relation": "next_to"}
- "sort by colour, red on left, blue on right": {"type": "sort", "groups": [{"colour": "red", "destination": "left"}, {"colour": "blue", "destination": "right"}]}
"""


def listen_for_command():
    """
    Capture audio from the microphone and transcribe it using Google Speech Recognition.
    Blocks until the user speaks and a result is returned.
    :return: Transcribed text string, or None if recognition failed.
    """

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        print("\n[Voice] Adjusting for ambient noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)

        print("[Voice] Listening... (speak your command)")
        try:
            audio = recognizer.listen(source, timeout=10)
        except sr.WaitTimeoutError:
            print("[Voice] No speech detected within timeout.")
            return None

    try:
        text = recognizer.recognize_google(audio)
        print(f"[Voice] You said: \"{text}\"")
        return text
    except sr.UnknownValueError:
        print("[Voice] Could not understand audio.")
        return None
    except sr.RequestError as e:
        print(f"[Voice] Google Speech API error: {e}")
        return None


def get_text_command():
    """
    Get a command via text input.
    :return: Text string from user input.
    """
    text = input("\n[Text] Enter command: ").strip()
    if not text:
        return None
    return text


def parse_command_with_llm(text):
    """
    Send the user's text command to Gemini and get back a structured JSON task.
    :param text: Natural language command string.
    :return: Parsed task dictionary, or None if parsing failed.
    """
    client = genai.Client()

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                max_output_tokens=300,
            ),
        )

        raw = response.text.strip()
        print(f"[LLM] Raw response: {raw}")

        # Gemini sometimes produces markdown
        if raw.startswith('```'):
            raw = raw.split('\n', 1)[1]
            raw = raw.rsplit('```', 1)[0]
            raw = raw.strip()

        task = json.loads(raw)
        print(f"[LLM] Parsed task: {json.dumps(task, indent=2)}")
        return task

    except json.JSONDecodeError as e:
        print(f"[LLM] Failed to parse JSON: {e}")
        print(f"[LLM] Raw output was: {raw}")
        return None
    except Exception as e:
        print(f"[LLM] Gemini API error: {e}")
        return None


def get_sim_objects(robot):
    """
    In sim mode, read object positions directly from CoppeliaSim and return
    them in the same format as the Pi would.
    :param robot: SimRobot instance.
    :return: List of dicts with 'colour', 'x', 'y' keys.
    """
    if hasattr(robot, 'discover_objects'):
        positions = robot.get_all_object_positions()
        colours = ['blue', 'green', 'red', 'yellow', 'orange', 'purple']
        detected = []
        for i, pos in enumerate(positions):
            detected.append({
                'colour': colours[i % len(colours)],
                'x': pos[0],
                'y': pos[1]
            })
        return detected
    else:
        pos = robot.get_object_position()
        return [{'colour': 'red', 'x': pos[0], 'y': pos[1]}]


def plan_task(task, detected_objects, goal_pos):
    """
    Convert a parsed LLM task into a list of (pick_position, place_position) pairs.
    :param task: Parsed task dict from the LLM (has 'type' key).
    :param detected_objects: List of dicts from Pi with 'colour', 'x', 'y'.
    :param goal_pos: Default goal position [x, y] in metres.
    :return: List of (pick_pos, place_pos) tuples, where each is [x, y].
             Returns empty list if planning fails.
    """
    task_type = task.get('type')
    pick_place_pairs = []
    sort_dests = SORT_DESTINATIONS_SIM if USE_SIM_MODE else SORT_DESTINATIONS_REAL

    if task_type == 'single':
        colour = task.get('pick_colour')
        matching = [o for o in detected_objects if o['colour'] == colour]

        if not matching:
            print(f"[Planner] No {colour} objects detected!")
            return []

        obj = matching[0]
        pick_pos = [obj['x'], obj['y']]

        place = task.get('place', 'goal')
        if place == 'goal':
            place_pos = goal_pos
        elif place in sort_dests:
            place_pos = sort_dests[place]
        else:
            ref_objects = [o for o in detected_objects if o['colour'] == place]
            if not ref_objects:
                print(f"[Planner] No {place} reference object found, using goal.")
                place_pos = goal_pos
            else:
                ref = ref_objects[0]
                place_pos = [ref['x'] + RELATIVE_OFFSET, ref['y']]

        pick_place_pairs.append((pick_pos, place_pos))

    elif task_type == 'multi':
        colour = task.get('pick_colour')
        matching = [o for o in detected_objects if o['colour'] == colour]

        if not matching:
            print(f"[Planner] No {colour} objects detected!")
            return []

        place = task.get('place', 'goal')
        if place == 'goal':
            place_pos = goal_pos
        else:
            ref_objects = [o for o in detected_objects if o['colour'] == place]
            place_pos = [ref_objects[0]['x'] + RELATIVE_OFFSET, ref_objects[0]['y']] if ref_objects else goal_pos

        for i, obj in enumerate(matching):
            offset_place = [place_pos[0], place_pos[1] + (i * RELATIVE_OFFSET)]
            pick_place_pairs.append(([obj['x'], obj['y']], offset_place))

    elif task_type == 'relative':
        pick_colour = task.get('pick_colour')
        ref_colour = task.get('reference_colour')
        relation = task.get('relation', 'next_to')

        pick_objs = [o for o in detected_objects if o['colour'] == pick_colour]
        ref_objs = [o for o in detected_objects if o['colour'] == ref_colour]

        if not pick_objs:
            print(f"[Planner] No {pick_colour} objects detected!")
            return []
        if not ref_objs:
            print(f"[Planner] No {ref_colour} reference objects detected!")
            return []

        pick_obj = pick_objs[0]
        ref_obj = ref_objs[0]

        offset_map = {
            'next_to':     [RELATIVE_OFFSET, 0],
            'left_of':     [0, -RELATIVE_OFFSET],
            'right_of':    [0,  RELATIVE_OFFSET],
            'in_front_of': [RELATIVE_OFFSET,  0],
            'behind':      [-RELATIVE_OFFSET, 0],
        }
        offset = offset_map.get(relation, [RELATIVE_OFFSET, 0])
        place_pos = [ref_obj['x'] + offset[0], ref_obj['y'] + offset[1]]

        pick_place_pairs.append(([pick_obj['x'], pick_obj['y']], place_pos))

    elif task_type == 'sort':
        groups = task.get('groups', [])

        for group in groups:
            colour = group.get('colour')
            dest_name = group.get('destination', 'center')
            dest_pos = sort_dests.get(dest_name, sort_dests['center'])

            matching = [o for o in detected_objects if o['colour'] == colour]
            for i, obj in enumerate(matching):
                offset_place = [dest_pos[0], dest_pos[1] + (i * RELATIVE_OFFSET)]
                pick_place_pairs.append(([obj['x'], obj['y']], offset_place))

    elif task_type == 'unknown':
        print(f"[Planner] LLM couldn't parse command: {task.get('message', '')}")
        return []

    else:
        print(f"[Planner] Unknown task type: {task_type}")
        return []

    print(f"[Planner] Planned {len(pick_place_pairs)} pick-place operations:")
    for i, (pick, place) in enumerate(pick_place_pairs):
        print(f"  {i+1}. Pick ({pick[0]:.3f}, {pick[1]:.3f}) -> Place ({place[0]:.3f}, {place[1]:.3f})")

    return pick_place_pairs


def execute_task(robot, model, scaler, non_binary_features, pick_place_pairs):
    """
    Execute a sequence of pick-place operations using the trained NN.
    :param robot: Robot interface (SimRobot or RealRobot).
    :param model: Trained PyTorch model.
    :param scaler: Feature scaler.
    :param non_binary_features: List of non-binary feature indices.
    :param pick_place_pairs: List of ([pick_x, pick_y], [place_x, place_y]) tuples.
    :return: List of (success, steps) results for each operation.
    """

    results = []

    for i, (pick_pos, place_pos) in enumerate(pick_place_pairs):
        print(f"\n{'='*50}")
        print(f"Operation {i+1}/{len(pick_place_pairs)}")
        print(f"  Pick:  ({pick_pos[0]:.3f}, {pick_pos[1]:.3f})")
        print(f"  Place: ({place_pos[0]:.3f}, {place_pos[1]:.3f})")
        print(f"{'='*50}")

        operation_succeeded = False

        # Point the robot at the planned object and goal for this operation
        set_target_positions(robot, pick_pos, place_pos)

        for step in range(max_steps):
            state = read_state(robot)
            print(f"  DEBUG state: {[f'{s:.3f}' for s in state]}")
            state = scale_state(state, scaler, non_binary_features)
            action = predict_action(state, model)
            print(f"  Step {step + 1}: {ACTIONS[action]}")
            select_action(robot, action)

            if USE_SIM_MODE:
                robot.sync_object_with_gripper(align_threshold)

                # Only check after gripper open (action 6)
                if action == 6:
                    if check_success(robot):
                        print(f"  Operation {i + 1} succeeded in {step + 1} steps!")
                        results.append((True, step + 1))
                        operation_succeeded = True
                        break
            else:
                # Real: only check after gripper open, move arm out of the way first
                if action == 6:
                    robot.move_gripper(250, 250, 50)
                    time.sleep(1)
                    robot.reset()
                    time.sleep(1)
                    if check_success(robot):
                        print(f"  Operation {i + 1} succeeded in {step + 1} steps!")
                        results.append((True, step + 1))
                        operation_succeeded = True
                        break

        if not operation_succeeded:
            results.append((False, max_steps))

        # Reset gripper and home arm between operations
        robot.gripper_open = True
        if hasattr(robot, 'object_gripped'):
            robot.object_gripped = False
        if hasattr(robot, 'gripped_flags'):
            robot.gripped_flags = [False] * len(robot.gripped_flags)
        if hasattr(robot, 'gripped_object_index'):
            robot.gripped_object_index = None
        if USE_SIM_MODE:
            robot.go_home()
        else:
            robot.reset()
        time.sleep(1.0)

    return results


def set_target_positions(robot, pick_pos, place_pos):
    """
    Set the object and goal positions on the robot for the next pick-place cycle.
    In sim: finds the nearest actual object handle to pick_pos and sets it as
    robot.object_handle so read_state() tracks the right object.
    :param robot: Robot interface.
    :param pick_pos: [x, y] of the object to pick up, in metres.
    :param place_pos: [x, y] of the placement target, in metres.
    """
    if USE_SIM_MODE:
        # Find which object handle is closest to the pick position
        best_idx = 0
        best_dist = float('inf')
        for idx, handle in enumerate(robot.object_handles):
            op = list(robot.sim.getObjectPosition(handle, robot.sim.handle_world))
            dist = math.sqrt((op[0] - pick_pos[0])**2 + (op[1] - pick_pos[1])**2)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        # Swap object_handle to point at the correct object
        robot.object_handle = robot.object_handles[best_idx]

        # Move goal marker to the place position
        robot.sim.setObjectPosition(
            robot.goal_handle, robot.sim.handle_world,
            [place_pos[0], place_pos[1], z_down]
        )
    else:
        robot.last_object_pos = [pick_pos[0], pick_pos[1], z_down]
        robot.goal_pos = [place_pos[0], place_pos[1], 0]


def main():
    """
    Main voice controller loop. Connects to the robot, loads the model,
    then enters a listen -> parse -> plan -> execute cycle.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set GEMINI_API_KEY environment variable first.")
        print("  export GEMINI_API_KEY='your_key_here'")
        return

    model, scaler, non_binary_features = load_model()

    if USE_SIM_MODE:
        robot = SimRobot()
        robot.connect(scene_path)
    else:
        robot = RealRobot()
        robot.connect(ip=REAL_ROBOT_IP, pi_ip=PI_IP, port=PI_SERVER_PORT)

    robot.start()

    default_goal = robot.get_goal_position()[:2]

    print("\n" + "=" * 60)
    print("VOICE CONTROLLER READY")
    print(f"  Mode:  {'Text' if USE_TEXT_INPUT else 'Voice'}")
    print(f"  Robot: {'Sim' if USE_SIM_MODE else 'Real'}")
    print(f"  Goal:  ({default_goal[0]:.3f}, {default_goal[1]:.3f})")
    print("  Say 'quit' or 'exit' to stop.")
    print("=" * 60)

    try:
        while True:
            # Step 1: Get command
            if USE_TEXT_INPUT:
                text = get_text_command()
            else:
                text = listen_for_command()

            if text is None:
                continue

            if text.lower().strip() in ('quit', 'exit', 'stop', 'bye'):
                print("[Controller] Shutting down.")
                break

            # Step 2: Parse with LLM
            print("\n[Controller] Parsing command with Gemini...")
            task = parse_command_with_llm(text)
            if task is None:
                print("[Controller] Failed to parse command. Try again.")
                continue

            if task.get('type') == 'unknown':
                say(f"Sorry, I didn't understand that. {task.get('message', '')}")
                continue

            # Step 3: Get objects from Pi and plan
            print("[Controller] Querying for objects...")
            if USE_SIM_MODE:
                detected = get_sim_objects(robot)
            else:
                detected = robot.get_objects_by_colour()

            if not detected:
                say("No objects detected. Please place objects and try again.")
                continue

            pick_place_pairs = plan_task(task, detected, default_goal)
            if not pick_place_pairs:
                say("Sorry, I couldn't plan any operations for that command.")
                continue

            # Step 4: Announce what we're about to do and confirm
            say(describe_task(task))
            print(f"\n[Controller] About to execute {len(pick_place_pairs)} operation(s).")
            confirm = input("  Proceed? (y/n): ").strip().lower()
            if confirm != 'y':
                print("[Controller] Cancelled.")
                continue

            # Step 5: Execute
            results = execute_task(robot, model, scaler, non_binary_features, pick_place_pairs)

            # Step 6: Report
            print(f"\n{'='*50}")
            print("RESULTS:")
            successes = sum(1 for s, _ in results if s)
            for i, (success, steps) in enumerate(results):
                status = "Success" if success else "Failed"
                print(f"  Operation {i+1}: {status} ({steps} steps)")
            print(f"  Total: {successes}/{len(results)} succeeded")
            print(f"{'='*50}")
            say(f"Done. {successes} out of {len(results)} operations succeeded.")

    except KeyboardInterrupt:
        print("\n[Controller] Interrupted.")

    finally:
        robot.stop()
        robot.disconnect()
        print("[Controller] Done.")


if __name__ == "__main__":
    main()
