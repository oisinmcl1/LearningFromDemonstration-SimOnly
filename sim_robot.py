"""
SimRobot: CoppeliaSim IRB 140 controller with analytical IK.

Direct joint control using the IRB 140's geometry.
At startup, does a calibration sweep to discover the actual joint-to-Cartesian mapping, then uses that for all positioning.

The IRB 140 is a standard 6R serial arm. For pick-and-place with gripper pointing down, we use:
  j1 = base rotation (XY angle)
  j2, j3 = shoulder + elbow (reach and height)
  j4, j5, j6 = wrist (fixed to keep gripper pointing down)
"""

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import math
import time
import random
import numpy as np

# Coppelia objects
PICKUP_OBJECT = "PickupObject"
GOAL_MARKER   = "GoalMarker"
TIP_NAME      = "tip"
TARGET_NAME   = "target"

# Workspace limits (for safety clamping)
Z_UP   = 0.35
Z_DOWN = 0.08

# Initial positions (if not randomising)
# First entry corresponds to the bare "PickupObject"; subsequent entries for "PickupObject0", "PickupObject1", …
FIXED_OBJECT_POSITIONS = [
    [0.40,  0.10, 0.08], # 0
    [0.40, -0.05, 0.08], # 1
    [0.42,  0.00, 0.08], # 2
]
FIXED_OBJECT_POS   = FIXED_OBJECT_POSITIONS[0]  # backward-compat alias
FIXED_GOAL_POS     = [0.40, -0.10, 0.08]

RANDOMISE_ON_RESET = False

# Safe workspace for randomisation and clamping (in meters)
# NOTE: must match generate_dataset.py bounds for model to generalise
WORKSPACE_X        = (0.35, 0.50)
WORKSPACE_Y        = (-0.20, 0.20)
WORKSPACE_Z_OBJ    = 0.08

# Randomisation bounds — match training data (generate_dataset.py)
RANDOM_X = (0.35, 0.47)
RANDOM_Y = (-0.10, 0.10)

# Minimum XY separation between objects when randomising positions
MIN_OBJECT_SEPARATION = 0.12


class SimRobot:
    def __init__(self):
        """
        Initialises robot state
        """
        self.sim            = None
        self.joint_handles  = []
        self.tip_handle     = None
        self.target_handle  = None
        # Multi-object support
        self.object_handles      = [] # list of all PickupObject handles
        self.object_handle       = None # alias object_handles[0] (backward compat)
        self.objects_gripped     = [] # per-object gripped flag
        self.gripped_object_index = None # index into object_handles, or None
        self.object_gripped      = False # backward-compat alias: True if any object is gripped
        self.goal_handle         = None
        self.gripper_open        = True

        # Calibration: maps (r, z) → (j2, j3) via lookup
        self._cal_j2 = None
        self._cal_j3 = None
        self._cal_r  = None
        self._cal_z  = None
        # Wrist angles to keep gripper pointing down
        self._wrist_j4 = 0.0
        self._wrist_j5 = 0.0
        self._wrist_j6 = 0.0


    def discover_objects(self):
        """
        Discovers all PickupObject instances in the scene and populates self.object_handles and related state.
        :return: None
        """
        handles = []

        try:
            handles.append(self.sim.getObject(f'/{PICKUP_OBJECT}')) # Backwards compat
        except Exception:
            pass

        i = 0
        while True:
            try:
                handles.append(self.sim.getObject(f'/{PICKUP_OBJECT}{i}')) # Look for PickupObject0, PickupObject1, etc until we get an exception
                i += 1
            except Exception:
                break

        if not handles:
            raise RuntimeError(f"[SimRobot] No objects matching '{PICKUP_OBJECT}' found in scene")

        self.object_handles       = handles
        self.object_handle        = handles[0]
        self.objects_gripped      = [False] * len(handles)
        self.gripped_object_index = None
        self.object_gripped       = False
        print(f"[SimRobot] Found {len(handles)} pickup object(s)")


    def random_positions_with_separation(self, n):
        """
        Generates n random (x, y) positions within the workspace bounds, ensuring that they are at least MIN_OBJECT_SEPARATION apart from each other.
        :param n: number of random positions to generate
        :return: List of n positions, each a list [x, y, z] with z fixed to WORKSPACE_Z_OBJ
        """
        positions = []
        attempts  = 0

        while len(positions) < n and attempts < 1000:
            # Generate a random candidate position
            candidate = [random.uniform(*RANDOM_X), random.uniform(*RANDOM_Y), WORKSPACE_Z_OBJ]

            r = math.sqrt(candidate[0] ** 2 + candidate[1] ** 2)
            if r < 0.36 or r > 0.48:
                continue  # skip this candidate as workspace bounds bad!

            # Check if it's too close to any existing position using euch distance in XY plane
            too_close = any(
                math.sqrt((candidate[0] - p[0])**2 + (candidate[1] - p[1])**2) < MIN_OBJECT_SEPARATION
                for p in positions
            )

            if not too_close:
                positions.append(candidate)
            attempts += 1

        # Fallback: pad with fixed positions if we couldn't place all objects
        for idx in range(len(positions), n):
            fallback = FIXED_OBJECT_POSITIONS[idx] if idx < len(FIXED_OBJECT_POSITIONS) else FIXED_OBJECT_POSITIONS[-1]
            positions.append(fallback[:])
            print(f"[SimRobot] Warning: could not find separated random position for object {idx}, using fixed position")

        return positions


    def connect(self, scene_path):
        """
        Connects to CoppeliaSim and loads the specified scene.
        :param scene_path: Path to the .ttt scene file to load in CoppeliaSim.
        :return: None
        """
        print("[SimRobot] Connecting to CoppeliaSim...")
        client   = RemoteAPIClient()
        self.sim = client.require('sim')
        self.sim.loadScene(scene_path)
        print(f"[SimRobot] Scene loaded: {scene_path}")


    def start(self):
        """
        Starts the simulation, finds object handles, and does initial calibration.
        :return: None
        """
        self.sim.startSimulation()
        print("[SimRobot] Simulation started")

        # Find handles and record initial wrist angles
        self.joint_handles = []
        for i in range(6):
            self.joint_handles.append(self.sim.getObject('/joint', {'index': i}))
        self.tip_handle    = self.sim.getObject(f'/{TIP_NAME}')
        self.target_handle = self.sim.getObject(f'/{TARGET_NAME}')
        self.goal_handle   = self.sim.getObject(f'/{GOAL_MARKER}')
        self.discover_objects()

        print(f"[SimRobot] Found 6 joints, tip={self.tip_handle}")

        time.sleep(2.0)

        # Record wrist angles from the initial pose (should keep gripper down)
        self._wrist_j4 = self.sim.getJointPosition(self.joint_handles[3])
        self._wrist_j5 = self.sim.getJointPosition(self.joint_handles[4])
        self._wrist_j6 = self.sim.getJointPosition(self.joint_handles[5])
        print(f"[SimRobot] Wrist angles: j4={math.degrees(self._wrist_j4):.1f}° "
              f"j5={math.degrees(self._wrist_j5):.1f}° j6={math.degrees(self._wrist_j6):.1f}°")

        self.calibrate() # calibration must be done after finding handles and recording wrist angles

        print(f"[SimRobot] Using local Z constants: z_up={Z_UP}, z_down={Z_DOWN}")

        # Move objects to initial positions and home the arm
        for idx, handle in enumerate(self.object_handles):
            pos = FIXED_OBJECT_POSITIONS[idx] if idx < len(FIXED_OBJECT_POSITIONS) else FIXED_OBJECT_POSITIONS[-1]
            self.sim.setObjectPosition(handle, self.sim.handle_world, pos)

        self.sim.setObjectPosition(self.goal_handle, self.sim.handle_world, FIXED_GOAL_POS)
        self.go_home()


    def calibrate(self):
        """
        Calibrates the arm by sweeping j2 and j3 and recording the resulting (r, z) of the tip.
        Maps out the reachable workspace in a grid and allows for fast lookup of (j2, j3) given a desired (r, z).
        j1 is fixed to 0.
        :return: None
        """
        print("[SimRobot] Calibrating (2D joint sweep)...")

        # Set j1=0 and wrist to fixed and set j2, j3 to zero to start in a known pose
        self.sim.setJointTargetPosition(self.joint_handles[0], 0.0)
        self.sim.setJointTargetPosition(self.joint_handles[3], self._wrist_j4)
        self.sim.setJointTargetPosition(self.joint_handles[4], self._wrist_j5)
        self.sim.setJointTargetPosition(self.joint_handles[5], self._wrist_j6)
        time.sleep(0.5)

        # Sweep ranges, linspace will create 20 evenly spaced values between -80 and 80 degrees for both j2 and j3
        j2_range = np.linspace(math.radians(-80), math.radians(80), 20)
        j3_range = np.linspace(math.radians(-80), math.radians(80), 20)

        # Record the resulting (r, z) for each (j2, j3)
        all_j2, all_j3, all_r, all_z = [], [], [], []

        # Sweep through j2 and j3 ranges, set the joints, and record the tip position
        for j2_val in j2_range:
            self.sim.setJointTargetPosition(self.joint_handles[1], j2_val)
            time.sleep(0.3)
            for j3_val in j3_range:
                self.sim.setJointTargetPosition(self.joint_handles[2], j3_val)
                time.sleep(0.12)

                # Get tip position and convert to (r, z) and store with corresponding (j2, j3)
                gp = self.sim.getObjectPosition(self.tip_handle, self.sim.handle_world)
                r = math.sqrt(gp[0]**2 + gp[1]**2)
                all_j2.append(j2_val)
                all_j3.append(j3_val)
                all_r.append(r)
                all_z.append(gp[2])

        # Convert lists to numpy arrays for easier processing and lookup
        self._cal_j2 = np.array(all_j2)
        self._cal_j3 = np.array(all_j3)
        self._cal_r  = np.array(all_r)
        self._cal_z  = np.array(all_z)

        # Print calibration summary and workspace limits
        r_min, r_max = float(np.min(self._cal_r)), float(np.max(self._cal_r))
        z_min, z_max = float(np.min(self._cal_z)), float(np.max(self._cal_z))
        print(f"[SimRobot] Calibration: {len(all_j2)} samples")
        print(f"[SimRobot] Reach: [{r_min:.3f}, {r_max:.3f}]m, Height: [{z_min:.3f}, {z_max:.3f}]m")

        # Restore to zero
        self.sim.setJointTargetPosition(self.joint_handles[1], 0.0)
        self.sim.setJointTargetPosition(self.joint_handles[2], 0.0)
        time.sleep(0.5)

        print("[SimRobot] Calibration complete")


    def lookup_joints(self, target_r, target_z):
        """
        Given a target (r, z), find the closest (j2, j3) from the calibration data.
        :param target_r: desired reach (distance from base in XY plane)
        :param target_z: desired height (Z coordinate)
        :return: (j2, j3) joint angles in radians
        """
        # Compute distance from target (r, z) to all calibration points and find the closest one
        r_range = np.ptp(self._cal_r) or 1.0
        z_range = np.ptp(self._cal_z) or 1.0

        # Normalize distances by the range to balance the importance of r and z in the lookup
        dr = (self._cal_r - target_r) / r_range
        dz = (self._cal_z - target_z) / z_range
        idx = np.argmin(dr**2 + dz**2) # find the index of the closest calibration point
        return float(self._cal_j2[idx]), float(self._cal_j3[idx])


    def set_arm(self, j1, j2, j3):
        """
        Set the arm joints to the specified angles, keeping the wrist fixed.
        :param j1: base rotation angle in radians
        :param j2: shoulder angle in radians
        :param j3: elbow angle in radians
        :return: None
        """
        self.sim.setJointTargetPosition(self.joint_handles[0], j1)
        self.sim.setJointTargetPosition(self.joint_handles[1], j2)
        self.sim.setJointTargetPosition(self.joint_handles[2], j3)
        self.sim.setJointTargetPosition(self.joint_handles[3], self._wrist_j4)
        self.sim.setJointTargetPosition(self.joint_handles[4], self._wrist_j5)
        self.sim.setJointTargetPosition(self.joint_handles[5], self._wrist_j6)


    def go_home(self):
        """
        Moves arm to a safe home position above the workspace center with the gripper open.
        :return: None
        """
        print("[SimRobot] Homing arm...")
        # Look up joints for the home position
        home_r = (WORKSPACE_X[0] + WORKSPACE_X[1]) / 2  # 0.4m
        j2, j3 = self.lookup_joints(home_r, Z_UP)

        # Set j1=0 for home position, and wrist angles are fixed to keep gripper down
        self.set_arm(0.0, j2, j3)
        self.wait_joints_settled()
        self.gripper_open = True
        time.sleep(0.3)

        gp = list(self.sim.getObjectPosition(self.tip_handle, self.sim.handle_world))
        print(f"[SimRobot] Home: ({gp[0]:.4f}, {gp[1]:.4f}, {gp[2]:.4f})")


    def stop(self):
        """
        Stops the simulation.
        :return: None
        """
        if self.sim is not None:
            try: self.sim.stopSimulation()
            except: pass
            print("[SimRobot] Simulation stopped")


    def disconnect(self):
        """
        Disconnects from CoppeliaSim and cleans up resources.
        :return: None
        """
        self.sim = None
        self.joint_handles = []
        print("[SimRobot] Disconnected")


    def reset(self):
        """
        Resets the simulation to the initial state, including randomising object and goal positions if enabled.
        :return: None
        """
        self.stop()
        time.sleep(0.5)
        self.sim.startSimulation()
        print("[SimRobot] Simulation restarted")
        time.sleep(2.0)

        # Find handles again (in case they were invalidated by the scene reload)
        self.joint_handles = []
        for i in range(6):
            self.joint_handles.append(self.sim.getObject('/joint', {'index': i}))
        self.tip_handle    = self.sim.getObject(f'/{TIP_NAME}')
        self.target_handle = self.sim.getObject(f'/{TARGET_NAME}')
        self.goal_handle   = self.sim.getObject(f'/{GOAL_MARKER}')
        self.discover_objects()

        # Place objects at their initial (or randomised) positions
        if RANDOMISE_ON_RESET:
            obj_positions = self.random_positions_with_separation(len(self.object_handles))
            goal_pos = [random.uniform(*RANDOM_X), random.uniform(*RANDOM_Y), WORKSPACE_Z_OBJ]

        else:
            obj_positions = []
            for idx in range(len(self.object_handles)):
                pos = FIXED_OBJECT_POSITIONS[idx] if idx < len(FIXED_OBJECT_POSITIONS) else FIXED_OBJECT_POSITIONS[-1]
                obj_positions.append(pos[:])
            goal_pos = FIXED_GOAL_POS[:]

        for handle, pos in zip(self.object_handles, obj_positions):
            self.sim.setObjectPosition(handle, self.sim.handle_world, pos)

        self.sim.setObjectPosition(self.goal_handle, self.sim.handle_world, goal_pos)
        self.go_home()


    def get_gripper_position(self):
        """
        Returns the current position of the gripper tip in world coordinates as a list [x, y, z].
        :return: List of gripper tip position [x, y, z] in world coordinates.
        """
        return list(self.sim.getObjectPosition(self.tip_handle, self.sim.handle_world))


    def get_object_position(self):
        """
        Returns the position of the first (or currently gripped) pickup object in world
        coordinates as a list [x, y, z].  Backward-compatible with single-object callers.
        :return: List of object position [x, y, z] in world coordinates.
        """
        return list(self.sim.getObjectPosition(self.object_handles[0], self.sim.handle_world))


    def get_all_object_positions(self):
        """
        Returns a list of [x, y, z] positions for every pickup object in the scene.
        :return: List of [x, y, z] lists, one per object in self.object_handles.
        """
        return [
            list(self.sim.getObjectPosition(h, self.sim.handle_world))
            for h in self.object_handles
        ]


    def get_goal_position(self):
        """
        Returns the current position of the goal marker in world coordinates as a list [x, y, z].
        :return: List of goal marker position [x, y, z] in world coordinates.
        """
        return list(self.sim.getObjectPosition(self.goal_handle, self.sim.handle_world))


    def get_gripper_state(self):
        """
        Returns whether the gripper is currently open (True) or closed (False).
        :return: Boolean indicating if the gripper is open (True) or closed (False).
        """
        return self.gripper_open


    def move_gripper(self, x, y, z):
        """
        Moves tip to [x, y, z] using calibration-based IK, with clamping to safe workspace.
        :param x: desired X coordinate of the gripper tip in world coordinates.
        :param y: desired Y coordinate of the gripper tip in world coordinates.
        :param z: desired Z coordinate of the gripper tip in world coordinates.
        :return: None
        """
        # Clamp to safe workspace so that we don't try to reach outside of what the arm can do (which can cause instability in the simulation)
        r = math.sqrt(x**2 + y**2)
        r = max(0.20, min(0.55, r))  # reach limits
        z = max(Z_DOWN - 0.02, min(Z_UP + 0.05, z))  # height limits

        # Reconstruct x, y from clamped r (preserve angle) if not at origin, otherwise leave as is (angle doesn't matter at origin)
        if math.sqrt(x**2 + y**2) > 0.001:
            angle = math.atan2(y, x)
            x = r * math.cos(angle)
            y = r * math.sin(angle)

        # Compute joint angles from target (x, y, z)
        j1 = math.atan2(y, x)
        j2, j3 = self.lookup_joints(r, z)

        # Set joints and wait for motion to complete
        self.set_arm(j1, j2, j3)
        self.wait_joints_settled()


    def set_gripper_state(self, open):
        """
        Sets gripper to open or closed
        :param open: Boolean indicating whether to open (True) or close (False) the gripper.
        :return: None
        """
        self.gripper_open = open

    def wait_joints_settled(self, timeout=10.0, tol=0.01):
        """
        Waits until all joints have reached their target positions within a specified tolerance, or until a timeout occurs.
        More for reliability and realism.
        :param timeout: maximum time to wait in seconds before giving up and printing a timeout warning.
        :param tol: tolerance in radians for considering a joint to have reached its target position.
        :return: None
        """
        deadline = time.time() + timeout # compute the absolute time at which we should stop waiting

        while time.time() < deadline:
            # Sleep briefly to avoid busy-waiting and give the simulation time to update joint positions
            time.sleep(0.2)
            all_ok = True
            for i in range(3):  # only check j1-j3, wrist is fixed
                actual = self.sim.getJointPosition(self.joint_handles[i]) # get the current position of joint i
                target = self.sim.getJointTargetPosition(self.joint_handles[i]) # get the target position of joint i

                # Check if the actual position is within the tolerance of the target position
                if abs(actual - target) > tol:
                    all_ok = False
                    break
            if all_ok:
                return True
        print("[SimRobot] wait_joints_settled TIMEOUT")
        return False


    def wait_for_motion_completion(self):
        """
        Waits for the current motion to complete by checking if joints have settled.
        :return: None
        """
        self.wait_joints_settled()


    def sync_object_with_gripper(self, threshold):
        """
        If the gripper is closed and any pickup object is within threshold distance of the tip,
        parent the nearest such object to the tip (latching grip).  On gripper open, release
        the currently gripped object.  Only one object may be gripped at a time.
        :param threshold: distance threshold in meters for considering a grip.
        :return: None
        """
        # If gripper is open, release whatever is currently gripped
        if self.gripper_open:
            if self.gripped_object_index is not None:
                handle = self.object_handles[self.gripped_object_index]
                self.objects_gripped[self.gripped_object_index] = False
                self.sim.setObjectParent(handle, -1, True) # unparent from tip, keepInPlace=True to preserve world position
                self.sim.setObjectInt32Param(handle, self.sim.shapeintparam_static, 0) # make object dynamic again so it can be affected by physics when released
                self.gripped_object_index = None
                self.object_gripped       = False
            return

        # If gripper is closed and nothing is gripped, find the nearest object in range
        if self.gripped_object_index is None:
            gp = list(self.sim.getObjectPosition(self.tip_handle, self.sim.handle_world))
            best_dist  = threshold * 3  # grip range (matches original behaviour)
            best_index = None

            # Iterate through all objects and find the closest one to the tip within the grip range
            for idx, handle in enumerate(self.object_handles):
                op   = list(self.sim.getObjectPosition(handle, self.sim.handle_world))
                dist = math.sqrt((gp[0]-op[0])**2 + (gp[1]-op[1])**2 + (gp[2]-op[2])**2)
                if dist < best_dist:
                    best_dist  = dist
                    best_index = idx

            # If we found an object to grip, parent it to the tip and mark it as gripped
            if best_index is not None:
                handle = self.object_handles[best_index]
                self.objects_gripped[best_index] = True
                self.gripped_object_index        = best_index
                self.object_gripped              = True   # backward-compat
                self.sim.setObjectInt32Param(handle, self.sim.shapeintparam_static, 1)
                # Parent object to tip — keepInPlace=True preserves world position
                self.sim.setObjectParent(handle, self.tip_handle, True)
