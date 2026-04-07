import pypot
import time
import math
import numpy as np

from pypot.dynamixel.io import Dxl320IO

OFFSETS = np.array([-0.166, 1.216, 0.284])

class Reacher:
    def __init__(self):
        ports = pypot.dynamixel.get_available_ports() 
        print("Found the following ports for the Dynamixel motors: ", ports)
        if len(ports) == 0:
            raise Exception("Unable to scan the dynamicel motor. Please make sure the U2D2 is correctly connected to your machine.")
        port = ports[0]
        self.dxl_io = Dxl320IO(port) 

        self.motor_IDs = self.dxl_io.scan([1, 2, 3])
        self.num_motors = len(self.motor_IDs)
        print(f"Found {self.num_motors} motors with IDs {self.motor_IDs} with current motor positions {self.get_joint_positions()}")

        raw = self.get_joint_positions()
        print(f"INIT POSITIONS: {raw}")
        
    def get_joint_positions(self):
        joint_positions = np.array(self.dxl_io.get_present_position(self.motor_IDs))
        return (np.deg2rad(joint_positions) - OFFSETS)

    def get_joint_position_by_id(self, id):
        pos = self.dxl_io.get_present_position(id)
        return (np.deg2rad(pos)[0] - OFFSETS[id])
    
    def set_joint_positions(self, joint_positions):
        joint_positions = np.rad2deg(joint_positions + OFFSETS)
        goal_dict = {}
        for i, motor_id in enumerate(self.motor_IDs):
            goal_dict[motor_id] = joint_positions[motor_id - 1]
        self.dxl_io.set_goal_position(goal_dict)
        time.sleep(0.001)

    def set_joint_position_by_id(self, joint_position, id):
        """
        joint_position should be in radians.
        """
        goal_dict = dict()
        goal_dict[id] = np.rad2deg(joint_position + OFFSETS[id])
        self.dxl_io.set_goal_position(goal_dict)
        time.sleep(0.001)

    def reset(self):
        self.set_joint_positions([0.0, 0.0, 0.0])


    
