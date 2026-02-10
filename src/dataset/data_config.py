# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
from pydantic import BaseModel, Field
from typing import Optional
from src.utils.schema import RotationType 
from .transform.base import ComposedModalityTransform, ModalityTransform
from .transform.concat import ConcatTransform
from .transform.state_action import StateActionToTensor, StateActionTransform
from src.utils.constants import TARGET_STATE_ROTATION_TYPE, TARGET_ACTION_ROTATION_TYPE, TARGET_STATE_ROTATION_DIM, TARGET_ACTION_ROTATION_DIM, AGIBOT_ABS_OR_RELA


class ModalityConfig(BaseModel):
    """Configuration for a modality."""

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""


class ModalityDef(BaseModel):
    source_column: str = Field(..., description="The original column name in the Parquet file")
    start: int = Field(..., description="Starting dimension index within the column")
    end: int = Field(..., description="Ending dimension index within the column")
    absolute: bool = True

    rotation_type: Optional[RotationType] = Field(None, description="Rotation representation type")
    continuous: bool = Field(True, description="Whether the data is continuous")


class BaseDataConfig(ABC):
    def __init__(self, embodiment_tag, use_fixed_view, max_view_num, 
                obs_indices=[0], action_indices=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]):
        self.embodiment_tag = embodiment_tag
        self.use_fixed_view = use_fixed_view
        self.max_view_num = max_view_num
        self.obs_indices = obs_indices
        self.action_indices = action_indices

    @abstractmethod
    def define_modalities(self) -> Dict[str, ModalityDef]:
        pass

    def get_sampling_indices(self) -> Dict[str, List[int]]:
        sampling_map = {}
        for key in self.VIDEO_KEYS + self.STATE_KEYS:
            sampling_map[key] = self.obs_indices
        for key in self.ACTION_KEYS:
            sampling_map[key] = self.action_indices
        return sampling_map

    @abstractmethod
    def get_transforms(self) -> ModalityTransform:
        pass

    def add_video_modality(self, modalities):
        if self.use_fixed_view:
            video_keys = [next(iter(self.VIDEO_SOURCE_COLUMNS))]
        elif self.max_view_num == -1:
            video_keys = list(self.VIDEO_SOURCE_COLUMNS.keys())
        else:
            max_view_num = min(self.max_view_num, len(self.VIDEO_SOURCE_COLUMNS))
            video_keys = random.sample(self.VIDEO_SOURCE_COLUMNS.keys(), max_view_num)
   
        for video_key in video_keys:
            modalities[video_key] = ModalityDef(source_column=self.VIDEO_SOURCE_COLUMNS[video_key], start=0, end=0)

        return modalities

class LiberoOriginDataConfig(BaseDataConfig):
    VIDEO_KEYS = ['video.top_view']
    VIDEO_SOURCE_COLUMNS = {'video.top_view': 'observation.images.image'}
    STATE_KEYS = ['state.state']
    ACTION_KEYS = ['action.action']

    LANGUAGE_KEYS = ['language.instruction']

    state_normalization_modes = {'state.state': 'min_max'} 
    action_normalization_modes = {'action.action': 'min_max'}

    state_action_type = {'state.state': "7-d absolute state (xyz,roll,pitch,yaw,pad) + 1-d gripper pos", 
                         'action.action': "6-d relative action (xyz,roll,pitch,yaw) + 1-d gripper pos"
                        }
    
    def define_modalities(self) -> Dict[str, ModalityDef]:
        modalities = {
            'language.instruction': ModalityDef(source_column='task_index', start=0, end=0),
            'state.state': ModalityDef(source_column='observation.state', start=0, end=8),
            'action.action': ModalityDef(source_column='action', start=0, end=7, absolute=False),
        }
        modalities = self.add_video_modality(modalities)
        return modalities

    def get_transforms(self) -> ModalityTransform:
        transforms = [
            StateActionToTensor(apply_to=self.STATE_KEYS),
            StateActionTransform(
                apply_to=self.STATE_KEYS,
                normalization_modes=self.state_normalization_modes
            ),

            StateActionToTensor(apply_to=self.ACTION_KEYS),
            StateActionTransform(
                apply_to=self.ACTION_KEYS,
                normalization_modes=self.action_normalization_modes
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class LiberoNoNormAbsDataConfig(LiberoOriginDataConfig):
    VIDEO_KEYS = ['video.top_view', 'video.wrist_view']
    VIDEO_SOURCE_COLUMNS = {
        'video.top_view': 'observation.images.image',
        'video.wrist_view': 'observation.images.wrist_image',
    }
    STATE_KEYS = ['state.eef_position', 'state.eef_rotation', 'state.libero_gripper_position']
    ACTION_KEYS = ['action.eef_position', 'action.eef_rotation', 'action.gripper_position']

    UNIFIED_MAPPING: Dict[str, Tuple[int, int]] = {
        'state.eef_position':     (0, 3),
        'state.eef_rotation':  (3, 6),
        'state.libero_gripper_position': (44, 46),

        'action.eef_position':    (0, 3),
        'action.eef_rotation': (3, 6),
        'action.gripper_position':(18, 19),
    }

    state_normalization_modes = {
    }
    
    action_normalization_modes = {
    }

    def get_feature_meta(self):
        return {'state.eef_position': ("3-d absolute eef position (xyz)", 3), 
                'state.eef_rotation': (f"{TARGET_STATE_ROTATION_DIM}-d absolute eef rotation ({TARGET_STATE_ROTATION_TYPE})", TARGET_STATE_ROTATION_DIM),
                'state.libero_gripper_position': ("2-d gripper position", 2),
                'action.eef_position': ("3-d relative eef position (xyz)", 3), 
                'action.eef_rotation': (f"{TARGET_ACTION_ROTATION_DIM}-d relative eef rotation ({TARGET_ACTION_ROTATION_TYPE})", TARGET_ACTION_ROTATION_DIM),
                'action.gripper_position': ("1-d gripper position"),
            }
    
    def define_modalities(self) -> Dict[str, ModalityDef]:
        modalities = {
            'language.instruction': ModalityDef(source_column='task_index', start=0, end=0),
            
            'state.eef_position': ModalityDef(source_column='observation.state', start=0, end=3),
            'state.eef_rotation': ModalityDef(source_column='observation.state', start=3, end=6, rotation_type="axis_angle"),
            'state.libero_gripper_position': ModalityDef(source_column='observation.state', start=6, end=8),

            'action.eef_position': ModalityDef(source_column='world_abs_action', start=0, end=3),
            'action.eef_rotation': ModalityDef(source_column='world_abs_action', start=3, end=6, rotation_type="axis_angle"),
            'action.gripper_position': ModalityDef(source_column='action', start=6, end=7),
        }
        modalities = self.add_video_modality(modalities)

        return modalities


class RobocasaHumanAbsDataConfig(BaseDataConfig):
    VIDEO_KEYS = ['video.left_view', 'video.right_view', 'video.wrist_view']
    VIDEO_SOURCE_COLUMNS = {
        'video.left_view': 'observation.images.left_view',
        'video.right_view': 'observation.images.right_view',
        'video.wrist_view': 'observation.images.wrist_view',
    }
    STATE_KEYS = [
        "state.eef_position",
        "state.eef_rotation",
        "state.gripper_qpos",
        "state.base_position",
        "state.base_rotation",
    ]
    ACTION_KEYS = [
        "action.eef_position",
        "action.eef_rotation",
        "action.gripper_position",
        "action.base_motion",
        "action.control_mode",
    ]

    UNIFIED_MAPPING: Dict[str, Tuple[int, int]] = {
        'state.eef_position':  (0, 3),
        'state.eef_rotation':  (3, 6),
        'state.gripper_qpos': (44, 46),
        'state.base_position': (70, 73),
        'state.base_rotation': (73, 76),

        'action.eef_position': (0, 3),
        'action.eef_rotation': (3, 6),
        'action.gripper_position': (18, 19),
        'action.base_motion': (70, 74),
        'action.control_mode': (74, 75),
    }

    LANGUAGE_KEYS = ['language.instruction']

    state_normalization_modes = {} 

    action_normalization_modes = {
        "action.gripper_position": "binary",
        "action.control_mode": "binary",
    }

    def get_feature_meta(self):
        return {'state.eef_position': ("3-d absolute eef position (xyz)", 3), 
                'state.eef_rotation': (f"{TARGET_STATE_ROTATION_DIM}-d absolute eef rotation ({TARGET_STATE_ROTATION_TYPE})", TARGET_STATE_ROTATION_DIM),
                'state.gripper_qpos': ("2-d gripper position", 2),
                'action.eef_position': ("3-d relative eef position (xyz)", 3), 
                'action.eef_rotation': (f"{TARGET_ACTION_ROTATION_DIM}-d relative eef rotation ({TARGET_ACTION_ROTATION_TYPE})", TARGET_ACTION_ROTATION_DIM),
                'action.gripper_position': ("1-d gripper position"),
            }
    
    def define_modalities(self) -> Dict[str, ModalityDef]:
        modalities = {
            'language.instruction': ModalityDef(source_column='task_index', start=0, end=0),

            'state.eef_position': ModalityDef(source_column='world_abs_state', start=0, end=3),
            'state.eef_rotation': ModalityDef(source_column='world_abs_state', start=3, end=6, rotation_type="axis_angle"),
            'state.gripper_qpos': ModalityDef(source_column='world_abs_state', start=6, end=8),
            'state.base_position': ModalityDef(source_column='observation.state', start=0, end=3),
            'state.base_rotation': ModalityDef(source_column='observation.state', start=3, end=7, rotation_type="quaternion"),

            'action.eef_position': ModalityDef(source_column='world_abs_action', start=0, end=3),
            'action.eef_rotation': ModalityDef(source_column='world_abs_action', start=3, end=6, rotation_type="axis_angle"),
            'action.gripper_position': ModalityDef(source_column='world_abs_action', start=6, end=7),
            'action.base_motion': ModalityDef(source_column='action', start=7, end=11, absolute=False),
            'action.control_mode': ModalityDef(source_column='action', start=11, end=12),
        }
        modalities = self.add_video_modality(modalities)
        return modalities

    def get_transforms(self) -> ModalityTransform:
        transforms = [
            StateActionToTensor(apply_to=self.STATE_KEYS),
            StateActionTransform(
                apply_to=self.STATE_KEYS,
                target_rotations={
                    "state.base_rotation": TARGET_STATE_ROTATION_TYPE
                },
            ),

            StateActionToTensor(apply_to=self.ACTION_KEYS),
            StateActionTransform(
                apply_to=self.ACTION_KEYS,
                normalization_modes=self.action_normalization_modes,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


# OPENX-EMBODIEDMENT
class BaseOxeWorldAbsAADataConfig(BaseDataConfig):
    STATE_KEYS = ['state.eef_position', 'state.eef_rotation', 'state.gripper_position'] 
    ACTION_KEYS = ['action.eef_position', 'action.eef_rotation', 'action.gripper_position']
    LANGUAGE_KEYS = ['language.instruction']

    UNIFIED_MAPPING: Dict[str, Tuple[int, int]] = {
        'state.eef_position':     (0, 3),
        'state.eef_rotation':  (3, 6),
        'state.gripper_position': (18, 19),

        'action.eef_position':    (0, 3),
        'action.eef_rotation': (3, 6),
        'action.gripper_position':(18, 19),
    }
 
    VIDEO_KEYS = []
    VIDEO_SOURCE_COLUMNS = {}

    def get_feature_meta(self):
        return {'state.eef_position': ("3-d absolute eef position (xyz)", 3), 
                'state.eef_rotation': (f"{TARGET_STATE_ROTATION_DIM}-d absolute eef rotation ({TARGET_STATE_ROTATION_TYPE})", TARGET_STATE_ROTATION_DIM),
                'state.gripper_position': ("1-d gripper position", 1),
                'action.eef_position': ("3-d relative eef position (xyz)", 3), 
                'action.eef_rotation': (f"{TARGET_ACTION_ROTATION_DIM}-d relative eef rotation ({TARGET_ACTION_ROTATION_TYPE})", TARGET_ACTION_ROTATION_DIM),
                'action.gripper_position': ("1-d gripper position"),
            }
    
    def define_modalities(self) -> Dict[str, ModalityDef]:
        modalities = {
            'language.instruction': ModalityDef(source_column='task_index', start=0, end=0),
            
            'state.eef_position': ModalityDef(source_column='world_abs_state', start=0, end=3),
            'state.eef_rotation': ModalityDef(source_column='world_abs_state', start=3, end=6, rotation_type="axis_angle"),
            'state.gripper_position': ModalityDef(source_column='world_abs_state', start=6, end=7),
            
            'action.eef_position': ModalityDef(source_column='world_abs_action', start=0, end=3),
            'action.eef_rotation': ModalityDef(source_column='world_abs_action', start=3, end=6, rotation_type="axis_angle"),
            'action.gripper_position': ModalityDef(source_column='world_abs_action', start=6, end=7), 
        }

        modalities = self.add_video_modality(modalities)

        return modalities
    
    def get_transforms(self) -> ModalityTransform:
        transforms = [
            StateActionToTensor(apply_to=self.STATE_KEYS),
            StateActionTransform(
                apply_to=self.STATE_KEYS,
            ),
            StateActionToTensor(apply_to=self.ACTION_KEYS),
            StateActionTransform(
                apply_to=self.ACTION_KEYS,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class OxeDroidWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.wrist_view", "video.ego_view", "video.ego_view_1"]
    VIDEO_SOURCE_COLUMNS = {
        'video.ego_view': 'observation.images.exterior_image_1_left',
        'video.ego_view_1': 'observation.images.exterior_image_2_left',
        'video.wrist_view': 'observation.images.wrist_image_left',
    }

class OxeBridgeWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.ego_view", "video.ego_view_1", "video.ego_view_2"]
    VIDEO_SOURCE_COLUMNS = {
        'video.ego_view': 'observation.images.image_0',
        'video.ego_view_1': 'observation.images.image_1',
        'video.ego_view_2': 'observation.images.image_2',
    }

class OxeBCZWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.ego_view"]
    VIDEO_SOURCE_COLUMNS = {'video.ego_view': 'observation.images.image'}

class OxeLanguageTableWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.ego_view"]
    VIDEO_SOURCE_COLUMNS = {'video.ego_view': 'observation.images.rgb'}

class OxeFractalWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.ego_view"]
    VIDEO_SOURCE_COLUMNS = {
        'video.ego_view': 'observation.images.image',
    }

class OxeKukaWorldAbsAADataConfig(BaseOxeWorldAbsAADataConfig):
    VIDEO_KEYS = ["video.ego_view"]
    VIDEO_SOURCE_COLUMNS = {
        'video.ego_view': 'observation.images.image',
    }


DATA_CONFIG_MAP = {
    # OpenX-Embodiment Dataset
    'oxe_droid_world_abs_aa': OxeDroidWorldAbsAADataConfig,
    'oxe_bridge_world_abs_aa': OxeBridgeWorldAbsAADataConfig,
    'oxe_bcz_world_abs_aa': OxeBCZWorldAbsAADataConfig,
    'oxe_language_table_world_abs_aa': OxeLanguageTableWorldAbsAADataConfig,
    'oxe_fractal_world_abs_aa': OxeFractalWorldAbsAADataConfig,
    'oxe_kuka_world_abs_aa': OxeKukaWorldAbsAADataConfig,
    
    # Libero
    "libero_nonorm_abs": LiberoNoNormAbsDataConfig,
    # Robocasa
    "robocasa_human_abs": RobocasaHumanAbsDataConfig,
}
