import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation as R

import torch
from src.benchmark.utils.service import ExternalRobotInferenceClient
from typing import Dict, Any
from tqdm import trange
import robosuite.utils.transform_utils as T

def hardware_obses_to_policy_obs_dict(arm_qpos, hand_qpos, camera_obs):
    obs_dict = {
        'state.state': np.concatenate([arm_qpos, hand_qpos]).reshape(1,-1), # (1,13)
        'video.camera_1_rgb': np.expand_dims(camera_obs['camera_1.rgb'], axis=0), # (1,256,256,3)
        'video.camera_2_rgb': np.expand_dims(camera_obs['camera_2.rgb'], axis=0), # (1,256,256,3)
        'annotation.human.action.task_description': ['Put the small cube on the big cube.'],
    }
    return obs_dict

def libero_orig_to_policy(obs, task_description):
    obs_dict = {
        'state.state': np.concatenate([obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).reshape(1,-1),
        'video.top_view': np.expand_dims(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), axis=0), # (1,256,256,3)
        'video.wrist_view': np.expand_dims(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), axis=0), # (1,256,256,3)
        'language.instruction': [task_description],
    }
    return obs_dict

def libero_to_policy(obs, task_description):
    obs_dict = {
        'state.state': np.concatenate([obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).reshape(1,-1),
        'state.eef_position': obs["robot0_eef_pos"].reshape(1,-1),
        'state.eef_rotation': T.quat2axisangle(obs["robot0_eef_quat"]).reshape(1,-1),
        'state.libero_gripper_position': obs["robot0_gripper_qpos"].reshape(1,-1),
        'video.top_view': np.expand_dims(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), axis=0), # (1,256,256,3)
        'video.wrist_view': np.expand_dims(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), axis=0), # (1,256,256,3)
        'language.instruction': [task_description],
    }
    return obs_dict


Obses_to_Policy_Obs_Dict = {
    "libero_orig": libero_orig_to_policy,
    "libero": libero_to_policy,
}

import numpy as np
from scipy.spatial.transform import Rotation as R

class Policy_Libero:
    def __init__(self, host="localhost", port=5555, exec_chunk_size=16, action_type="eef_relative"):
        self.policy = ExternalRobotInferenceClient(host=host, port=port)
        self.exec_chunk_size = exec_chunk_size

        # world_delta, world_abs, world_relative, eef_delta, eef_relative
        self.action_type = action_type

        self.reset()

    def reset(self):
        self.t = 0
        self.action_chunk = []

    def get_action(self, obs_dict):
        if self.t == self.exec_chunk_size or self.t >= len(self.action_chunk):
            self.t = 0

        if self.t == 0:
            action_chunk = self.policy.get_action(obs_dict)

            self.action_chunk = np.concatenate([np.array(v) for v in action_chunk.values()], axis=-1)

            if self.action_chunk.ndim == 3 and self.action_chunk.shape[0] == 1:
                self.action_chunk = self.action_chunk.squeeze(0)

            self.ref_state = obs_dict['state.state'].flatten()

        current_state = obs_dict['state.state'].flatten()
        action = self.action_chunk[self.t]

        if "eef_delta" in self.action_type:
            current_rot_vec = current_state[3:6]
            current_rotation = R.from_rotvec(current_rot_vec)

            delta_pos_local = action[:3]
            delta_rot_vec_local = action[3:6]
            
            # World_delta = R_current * Local_delta
            world_delta_pos = current_rotation.apply(delta_pos_local)

            # R_delta_world = R_curr * R_delta_local * R_curr.inv()
            delta_rotation_local = R.from_rotvec(delta_rot_vec_local)
            
            new_world_rotation = current_rotation * delta_rotation_local
            
            # diff = R_new * R_curr^(-1)
            world_delta_rotation = new_world_rotation * current_rotation.inv()
            world_delta_rotvec = world_delta_rotation.as_rotvec()

            gripper_action = action[6:] if len(action) > 6 else []
            transformed_action = np.concatenate([world_delta_pos, world_delta_rotvec, gripper_action])

        elif "eef_relative" in self.action_type:
            ref_pos = self.ref_state[:3]
            ref_rot_vec = self.ref_state[3:6]
            ref_rotation = R.from_rotvec(ref_rot_vec)

            relative_pos = action[:3]
            relative_rot_vec = action[3:6]
            relative_rotation = R.from_rotvec(relative_rot_vec)

            target_world_pos = ref_pos + ref_rotation.apply(relative_pos)
            target_world_rotation = ref_rotation * relative_rotation

            current_pos = current_state[:3]
            current_rot_vec = current_state[3:6]
            current_rotation = R.from_rotvec(current_rot_vec)
            
            delta_pos_world = target_world_pos - current_pos
            
            # R_target = R_delta_world * R_curr  =>  R_delta_world = R_target * R_curr^(-1)
            delta_rotation_world = target_world_rotation * current_rotation.inv()
            delta_rotvec_world = delta_rotation_world.as_rotvec()

            gripper_action = action[6:] if len(action) > 6 else []
            transformed_action = np.concatenate([delta_pos_world, delta_rotvec_world, gripper_action])

        elif "world_abs" in self.action_type:

            current_pos = current_state[:3]
            current_rot_vec = current_state[3:6]
            current_rotation = R.from_rotvec(current_rot_vec)

            target_pos = action[:3]
            target_rot_vec = action[3:6]
            target_rotation = R.from_rotvec(target_rot_vec)

            # Delta: Target - Current
            delta_pos = target_pos - current_pos
            # R_target = R_delta * R_curr  =>  R_delta = R_target * R_curr^(-1)
            delta_rotation = target_rotation * current_rotation.inv()
            delta_rot_vec = delta_rotation.as_rotvec()

            gripper_action = action[6:]
            transformed_action = np.concatenate([delta_pos, delta_rot_vec, gripper_action])

        elif "world_relative" in self.action_type:

            current_pos = current_state[:3]
            current_rot_vec = current_state[3:6]
            current_rotation = R.from_rotvec(current_rot_vec)
            
            ref_pos = self.ref_state[:3]
            ref_rot_vec = self.ref_state[3:6]
            ref_rotation = R.from_rotvec(ref_rot_vec)

            rel_pos_world = action[:3]
            rel_rot_vec_world = action[3:6]
            rel_rotation_world = R.from_rotvec(rel_rot_vec_world)

            target_pos = ref_pos + rel_pos_world
            target_rotation = rel_rotation_world * ref_rotation

            delta_pos = target_pos - current_pos
            delta_rotation = target_rotation * current_rotation.inv()
            
            gripper_action = action[6:]
            transformed_action = np.concatenate([delta_pos, delta_rotation.as_rotvec(), gripper_action])

        elif "world_delta" in self.action_type:
            transformed_action = action

        self.t += 1
        return transformed_action

class Policy_Robocasa:
    def __init__(self, host="localhost", port=5555, exec_chunk_size=16, action_type="eef_relative"):
        self.policy = ExternalRobotInferenceClient(host=host, port=port)
        self.exec_chunk_size = exec_chunk_size
        self.action_type = action_type
        self.reset()

    def reset(self):
        self.t = 0
        self.action_chunk = []
        self.ref_state_dict = {}

    def get_action(self, obs_dict):
        if self.t == self.exec_chunk_size or self.t >= len(self.action_chunk):
            self.t = 0

        curr_eef_pos = obs_dict['state.eef_position'].flatten() # (3,)
        curr_eef_rotvec = obs_dict['state.eef_rotation'].flatten() # (3,)
        curr_rotation = R.from_rotvec(curr_eef_rotvec)

        if self.t == 0:
            action_dict = self.policy.get_action(obs_dict)
            
            raw_gripper = 1. - np.array(action_dict["action.gripper_position"]).reshape(15, -1)
            self.action_chunk = np.concatenate([
                np.array(action_dict["action.eef_position"]).reshape(15, -1),
                np.array(action_dict["action.eef_rotation"]).reshape(15, -1),
                2. * raw_gripper - 1.,
                np.array(action_dict["action.base_motion"]).reshape(15, -1),
                2. * np.array(action_dict["action.control_mode"]).reshape(15, -1) - 1.,
            ], axis=-1)

            self.ref_state_dict = {
                'pos': curr_eef_pos.copy(),
                'rot': curr_eef_rotvec.copy(),
                'R': curr_rotation
            }

        raw_action = self.action_chunk[self.t]

        arm_action_pos = raw_action[0:3]
        arm_action_rot = raw_action[3:6]
        
        other_actions = raw_action[6:] 

        final_arm_pos_delta = None
        final_arm_rot_delta = None
        
        if "world_delta" in self.action_type:
            final_arm_pos_delta = arm_action_pos
            final_arm_rot_delta = arm_action_rot

        elif "world_abs" in self.action_type:
            # Target World Pose -> World Delta
            target_pos = arm_action_pos
            target_rotation = R.from_rotvec(arm_action_rot)
            
            final_arm_pos_delta = target_pos - curr_eef_pos
            final_arm_rot_delta = (target_rotation * curr_rotation.inv()).as_rotvec()

        elif "world_relative" in self.action_type:
            # Ref + Action (World Aligned) -> Target -> World Delta
            ref_pos = self.ref_state_dict['pos']
            ref_R = self.ref_state_dict['R']
            
            target_pos = ref_pos + arm_action_pos

            target_rotation = R.from_rotvec(arm_action_rot) * ref_R
            
            final_arm_pos_delta = target_pos - curr_eef_pos
            final_arm_rot_delta = (target_rotation * curr_rotation.inv()).as_rotvec()

        elif "eef_delta" in self.action_type:
            # Local Delta -> World Delta
            final_arm_pos_delta = curr_rotation.apply(arm_action_pos)
            
            # Rot: R_new = R_curr * R_delta_local
            delta_rot_local = R.from_rotvec(arm_action_rot)
            new_world_rotation = curr_rotation * delta_rot_local
            final_arm_rot_delta = (new_world_rotation * curr_rotation.inv()).as_rotvec()

        elif "eef_relative" in self.action_type:
            # Ref * Action (Local) -> Target -> World Delta
            ref_pos = self.ref_state_dict['pos']
            ref_R = self.ref_state_dict['R']
            
            # Target = Ref + (Ref_R * Action_Pos)
            target_pos = ref_pos + ref_R.apply(arm_action_pos)
            
            # R_target = R_ref * R_action_local
            target_rotation = ref_R * R.from_rotvec(arm_action_rot)
            
            final_arm_pos_delta = target_pos - curr_eef_pos
            final_arm_rot_delta = (target_rotation * curr_rotation.inv()).as_rotvec()
        
        else:
            raise ValueError(f"Unknown Robocasa action type: {self.action_type}")

        transformed_action = np.concatenate([
            final_arm_pos_delta, 
            final_arm_rot_delta, 
            other_actions
        ])
        
        self.t += 1
        return transformed_action
