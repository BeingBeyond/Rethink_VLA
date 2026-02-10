import torch
import numpy as np
import json
import glob
from PIL import Image
from safetensors import safe_open
from pathlib import Path
from copy import deepcopy
from transformers import AutoTokenizer
from typing import Dict, Any, Union, List
from pathlib import Path
from abc import ABC, abstractmethod
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.configuration_utils import PretrainedConfig

from src.utils.schema import EmbodimentTag
from src.utils.schema import DatasetMetadata
from src.dataset.data_config import DATA_CONFIG_MAP, ModalityConfig
from src.dataset.preprocess import build_vit_transform_base as build_transform_base
from src.model.beingvla import BeingH
from src.model.model_config import BeingHConfig

from src.model.vit_model.internvit_navit import InternVisionConfig, InternVisionModel
from src.model.llm.qwen2 import Qwen2Tokenizer
from src.model import Qwen2ForCausalLM, Qwen2Config, Qwen3ForCausalLM, Qwen3MoEForCausalLM, Qwen3Config
from src.model.layers import InternVLConnector

AutoConfig.register("beingh", BeingHConfig)
AutoModel.register(BeingHConfig, BeingH)

def load_safetensors(path):
    safetensor_files = glob.glob(f"{path}/*.safetensors")
    print(f"Found {len(safetensor_files)} .safetensors files, starting to load...")
    state_dict = {}
    for file_path in safetensor_files:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    print("Finished loading weights from .safetensors files.")
    return state_dict

class BasePolicy(ABC):
    @abstractmethod
    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        Abstract method to get the action for a given state.

        Args:
            observations: The observations from the environment.

        Returns:
            The action to take in the environment in dictionary format.
        """
        raise NotImplementedError

    @abstractmethod
    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """
        Return the modality config of the policy.
        """
        raise NotImplementedError


# Helper functions
def unsqueeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unsqueeze the values of a dictionary.
    This converts the data to be batched of size 1.
    """
    unsqueezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            unsqueezed_data[k] = np.expand_dims(v, axis=0)
        elif isinstance(v, list):
            unsqueezed_data[k] = np.array(v)
        elif isinstance(v, torch.Tensor):
            unsqueezed_data[k] = v.unsqueeze(0)
        else:
            unsqueezed_data[k] = v
    return unsqueezed_data


def squeeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Squeeze the values of a dictionary. This removes the batch dimension (axis=0).
    NOTE: We use axis=0 explicitly to avoid removing other size-1 dimensions
    (e.g., gripper_position with shape (1, 16, 1) should become (16, 1), not (16,))
    """
    squeezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            squeezed_data[k] = np.squeeze(v, axis=0)  # Only remove batch dimension
        elif isinstance(v, torch.Tensor):
            squeezed_data[k] = v.squeeze(0)  # Only remove batch dimension
        else:
            squeezed_data[k] = v
    return squeezed_data


class InternVLPolicy(BasePolicy):
    def __init__(
        self,
        model_path: str,
        data_config_name: str,
        dataset_name: str,
        model_name: str,
        embodiment_tag: str,
        instruction_template: str,
        llm_template_name: str = "internvl2_5",
        prop_pos: str = "front",
        max_view_num: int = -1,
        use_fixed_view: bool = False,
        action_attn_mode: str = "causal",
        device: Union[int, str] = "cuda" if torch.cuda.is_available() else "cpu",
        # Flow matching parameter override
        num_inference_timesteps: int = None,
        # Metadata variant selection
        metadata_variant: str = None,
        stats_selection_mode: str = "auto",
    ):
        self.device = torch.device(device)
        self.model_path = model_path
        self.data_config_name = data_config_name
        self.prop_pos = prop_pos

        self.embodiment_tag = EmbodimentTag(embodiment_tag)
        # 1.1 modality configs and transforms
        DataConfigClass = DATA_CONFIG_MAP[self.data_config_name]

        self.action_attn_mode = action_attn_mode
        self.use_fixed_view = use_fixed_view
        self.max_view_num = max_view_num

        self.data_config = DataConfigClass(
            embodiment_tag=self.embodiment_tag,
            use_fixed_view=self.use_fixed_view,
            max_view_num=self.max_view_num,
            obs_indices=[0],
            action_indices=list(range(16)),
        )

        self.unified_mapping = self.data_config.UNIFIED_MAPPING

        self._modality_transform = self.data_config.get_transforms()
        self._modality_transform.eval()

        self.dataset_name = dataset_name

        # Metadata variant selection
        self.metadata_variant = metadata_variant
        self.stats_selection_mode = stats_selection_mode

        self._load_metadata(Path(self.model_path) / "experiment_cfg")

        print(f"--- Loading model components from {self.model_path}/{model_name} ---")

        config = BeingHConfig.from_pretrained(f"{self.model_path}/{model_name}")
        llm_config_dict = config.llm_config
        vit_config_dict = config.vit_config

        VERSION_CONFIGS = {
            "qwen3": (Qwen3Config, Qwen3ForCausalLM, AutoTokenizer),
        }

        llm_version_prefix = None
        if hasattr(llm_config_dict, 'layer_module') and llm_config_dict.layer_module and 'Qwen3' in llm_config_dict.layer_module:
            llm_version_prefix = "qwen3"
        elif hasattr(llm_config_dict, 'architectures') and llm_config_dict.architectures and 'Qwen3ForCausalLM' in llm_config_dict.architectures:
            llm_version_prefix = "qwen3"

        llm_config_data = llm_config_dict.to_dict()
        expert_config_data = llm_config_data.get('expert_config')
        if len(expert_config_data['moe_layer_ids'])>0:
            llm_version_prefix += "_moe"

        print(f"Detected LLM version prefix: {llm_version_prefix}")
        QwenConfigClass, LanguageModelClass, _ = VERSION_CONFIGS[llm_version_prefix]
        print(f"Dynamically selected Language Model Class: {LanguageModelClass.__name__}")

        llm_config_obj = QwenConfigClass.from_dict(llm_config_data)

        if expert_config_data:
            if not isinstance(expert_config_data, dict):
                expert_config_data = expert_config_data.to_dict()
            expert_config_obj = QwenConfigClass.from_dict(expert_config_data)
            llm_config_obj.expert_config = expert_config_obj

        vit_config_data = vit_config_dict.to_dict()
        vit_config_obj = InternVisionConfig.from_dict(vit_config_data)

        config.llm_config = llm_config_obj
        config.vit_config = vit_config_obj

        language_model = LanguageModelClass(config.llm_config)
        vit_model = InternVisionModel(config.vit_config)
        connector = InternVLConnector(
            llm_hidden_size=config.llm_config.hidden_size,
            vit_hidden_size=config.vit_config.hidden_size,
            downsample_ratio=config.downsample_ratio,
        )
        self.model = BeingH(language_model, vit_model, connector, config)

        print(f"--- Loading state dict into the assembled model ---")
        state_dict = load_safetensors(f"{self.model_path}/{model_name}")   # 
        
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device, dtype=torch.bfloat16)
        self.model.eval()

        # =====================================================
        # Flow Matching Parameter Override
        # =====================================================
        if num_inference_timesteps is not None:
            print(f"Overriding num_inference_timesteps: {self.model.config.num_inference_timesteps} -> {num_inference_timesteps}")
            self.model.config.num_inference_timesteps = num_inference_timesteps
            self.model.num_inference_timesteps = num_inference_timesteps

        # =====================================================
        # Core Model Configuration
        # =====================================================
        self.action_chunk_length = self.model.config.action_chunk_length

        patch_size = self.model.config.vit_config.patch_size
        self.model.num_image_token = int((self.model.config.force_image_size // patch_size) ** 2 * (0.5 ** 2))
        self.tokenizer = AutoTokenizer.from_pretrained(f"{self.model_path}/{model_name}", use_fast=False, trust_remote_code=True)
        self._get_special_token_ids()

        self.instruction_template = instruction_template

        self.language_key = self.data_config.LANGUAGE_KEYS[0]
        self.num_images = len(self.data_config.VIDEO_KEYS)
        self.num_image_token = self.model.num_image_token
        self.gen_action_type = self.model.config.gen_action_type
        # For flow matching: action_token_num must equal action_chunk_length
        self.action_token_num = self.action_chunk_length

        self.image_transform = build_transform_base(
            is_train=False,
            force_image_size=self.model.config.force_image_size,
            pad2square=False,
            normalize_type='imagenet'
        )

        print("--- InternVLPolicy initialized successfully ---")


    def _get_special_token_ids(self):
        tokens = [
            '<|im_start|>', '<|im_end|>', '<img>', '</img>',
            '<|state_start|>', '<|state_end|>'
        ]
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        
        self.bos_token_id, self.eos_token_id, self.start_of_image, self.end_of_image, \
        self.start_of_state, self.end_of_state = token_ids
        
        self.newline_token_id = self.tokenizer.encode('\n')[0]
        assert len(self.tokenizer.encode('\n'))==1
        
        self.action_token_ids = self.tokenizer.convert_tokens_to_ids(
            [f'<ACTION_TOKEN_{i}>' for i in range(self.model.config.action_token_num)]
        )
        if not isinstance(self.action_token_ids, list):
            self.action_token_ids = [self.action_token_ids]

    def _load_metadata(self, exp_cfg_dir: Path):
        metadata_path = exp_cfg_dir / f"{self.dataset_name}_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"metadata.json not found at {metadata_path}. "
                "This file is required for normalization statistics."
            )

        with open(metadata_path, "r") as f:
            all_metadatas = json.load(f)

        metadata_dict = all_metadatas.get(self.dataset_name)
        if metadata_dict is None:
            raise ValueError(
                f"No metadata found for dataset: '{self.dataset_name}' in {metadata_path}"
            )

        variants_key = f"{self.dataset_name}_variants"
        self.stats_level = "unknown"
        self.stats_source = "default"

        if variants_key in all_metadatas:
            # Variants detected - enable variant selection
            available_variants = list(all_metadatas[variants_key].keys())
            print(f"\n[Metadata Variants] Available: {available_variants}")

            # Separate Level 1 (task) and Level 2 (embodiment) variants for display
            task_variants = [v for v in available_variants
                           if all_metadatas[variants_key][v].get('stats_level') == 'task']
            embodiment_variants = [v for v in available_variants
                                  if all_metadatas[variants_key][v].get('stats_level') == 'embodiment']

            if task_variants:
                print(f"  Level 1 (task): {task_variants}")
            if embodiment_variants:
                print(f"  Level 2 (embodiment): {embodiment_variants}")

            # Select metadata based on user preference
            if self.metadata_variant == "merged":
                # User requested merged statistics (use default top-level)
                print(f"  ✓ Using merged statistics from all variants")
                self.stats_level = metadata_dict.get('stats_level', 'merged')
                self.stats_source = "merged"

            elif self.metadata_variant and self.metadata_variant != "merged":
                # User requested specific variant
                if self.metadata_variant in all_metadatas[variants_key]:
                    metadata_dict = all_metadatas[variants_key][self.metadata_variant]
                    self.stats_level = metadata_dict.get('stats_level', 'unknown')
                    self.stats_source = f"variant:{self.metadata_variant}"
                    print(f"  ✓ Using variant: '{self.metadata_variant}' (level: {self.stats_level})")

                    # If this is an embodiment-level variant with stats_path, load from there
                    if self.stats_level == "embodiment" and "stats_path" in metadata_dict:
                        stats_path = metadata_dict["stats_path"]
                        print(f"    Stats path: {stats_path}")
                        if "merged_from" in metadata_dict:
                            print(f"    Merged from: {metadata_dict['merged_from']}")
                else:
                    print(f"  ⚠ Requested variant '{self.metadata_variant}' not found, using default")
                    # Fall through to auto-select

            if not self.metadata_variant or (self.metadata_variant and self.metadata_variant not in all_metadatas[variants_key] and self.metadata_variant != "merged"):
                if self.stats_selection_mode == "task" and task_variants:
                    first_task = task_variants[0]
                    metadata_dict = all_metadatas[variants_key][first_task]
                    self.stats_level = "task"
                    self.stats_source = f"auto:task:{first_task}"
                    print(f"  → Auto-selected (task): '{first_task}'")

                elif self.stats_selection_mode == "embodiment" and embodiment_variants:
                    first_emb = embodiment_variants[0]
                    metadata_dict = all_metadatas[variants_key][first_emb]
                    self.stats_level = "embodiment"
                    self.stats_source = f"auto:embodiment:{first_emb}"
                    print(f"  → Auto-selected (embodiment): '{first_emb}'")

                elif self.stats_selection_mode == "auto":
                    first_variant = available_variants[0]
                    metadata_dict = all_metadatas[variants_key][first_variant]
                    self.stats_level = metadata_dict.get('stats_level', 'auto')
                    self.stats_source = f"auto:{first_variant}"
                    print(f"  → Auto-selected: '{first_variant}' (level: {self.stats_level})")

                else:
                    self.stats_level = metadata_dict.get('stats_level', 'default')
                    self.stats_source = "default"
                    print(f"  → Using default top-level metadata")

        else:
            if "statistics" not in metadata_dict and isinstance(metadata_dict, dict):
                print(f"Warning: Keys: {list(metadata_dict.keys())}")
                first_key = next(iter(metadata_dict))
                print(f"key: {first_key}")
                metadata_dict = metadata_dict[first_key]
                self.stats_source = f"legacy:{first_key}"
            else:
                self.stats_source = "legacy:direct"

        if "embodiment_tag" in metadata_dict:
            print(f"[Metadata] Embodiment tag: {metadata_dict['embodiment_tag']}")

        print(f"[Metadata] Stats level: {self.stats_level}, Source: {self.stats_source}")

        metadata = DatasetMetadata.model_validate(metadata_dict)

        self._modality_transform.set_metadata(metadata)
        self.metadata = metadata
        print(f"Successfully loaded and set metadata for dataset '{self.dataset_name}'.")

    @torch.no_grad()
    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:

        is_batch = self._check_is_batched(observations)
        if not is_batch:
            observations = unsqueeze_dict_values(observations)

        processed_obs = self._modality_transform(observations)

        packed_inputs = self._prepare_packed_inputs(processed_obs, observations[self.language_key])
        for key, value in packed_inputs.items():
            if isinstance(value, torch.Tensor):
                packed_inputs[key] = value.to(self.device, non_blocking=True)

        model_pred = self.model.get_action_bagel(**packed_inputs)
        action_pred = model_pred["action_pred"]

        # action_pred shape: (B * chunk_length, action_dim)
        action_chunk = action_pred.reshape(1, self.action_chunk_length, -1)  # (1, chunk_length, action_dim)

        action_pred_cpu = action_chunk.cpu().to(torch.float32)

        sliced_action_dict = {}
        for key, (start, end) in self.unified_mapping.items():
            if key.startswith('action.'):
                sliced_action_dict[key] = action_pred_cpu[:, :, start:end]

        unnormalized_action_dict = self._modality_transform.unapply(sliced_action_dict)

        if not is_batch:
            unnormalized_action_dict = squeeze_dict_values(unnormalized_action_dict)

        result = {k: v.tolist() for k, v in unnormalized_action_dict.items()}

        return result

    def _prepare_packed_inputs(self, processed_obs: Dict[str, Any], instructions: List[str]) -> Dict[str, Any]:

        unified_state_dim = self.model.unified_state_dim
        first_state_key = next((k for k in processed_obs if k.startswith('state.')), None)

        N, _ = processed_obs[first_state_key].shape
        
        state_tensor = torch.zeros(N, unified_state_dim, dtype=torch.float32)

        for key, (start, end) in self.unified_mapping.items():
            if key.startswith('state.') and key in processed_obs:
                source_tensor = processed_obs[key]
                
                expected_dim = end - start
                if source_tensor.shape[-1] != expected_dim:
                    raise ValueError(f"Dimension mismatch for key '{key}'. Mapping expects {expected_dim}, got {source_tensor.shape[2]}")
                
                state_tensor[:, start:end] = source_tensor

        video_keys = self.data_config.VIDEO_KEYS

        all_frames = []
        for key in video_keys:
            
            video_np = processed_obs[key]

            for f_idx in range(video_np.shape[0]):
                all_frames.append(Image.fromarray(video_np[f_idx]))
            
        pixel_values = torch.stack([self.image_transform(img) for img in all_frames])
        
        system_prompt = f"system\n{self.model.system_message}"
        system_ids = self.tokenizer.encode(system_prompt)

        user_prompt = "user\n"
        user_ids = self.tokenizer.encode(user_prompt)
        
        assistant_prompt = "assistant\n"
        assistant_ids = self.tokenizer.encode(assistant_prompt)

        inst_formatted = self.instruction_template.format(
            task_description=instructions[0], k=self.action_chunk_length
        )
        inst_ids = self.tokenizer.encode(inst_formatted)
        
        packed_text_ids, packed_text_indexes = [], []
        packed_vit_token_indexes, packed_state_indexes, packed_action_indexes = [], [], []
        packed_position_ids = []
        split_lens, attn_modes = [], []
        
        curr = 0
        curr_rope_id = 0

        # === Block 1: System Turn ===
        # is_bos: True, is_eos: True
        #block_ids = [self.bos_token_id] + system_ids + [self.eos_token_id]
        block_ids = [self.bos_token_id] + system_ids + [self.eos_token_id, self.newline_token_id]
        packed_text_ids.extend(block_ids)
        packed_text_indexes.extend(range(curr, curr + len(block_ids)))
        packed_position_ids.extend(range(curr_rope_id, curr_rope_id + len(block_ids)))
        curr += len(block_ids)
        curr_rope_id += len(block_ids)
        split_lens.append(len(block_ids))
        attn_modes.append("causal")

        # === Block 2: Content Block (wrapped in a strange assistant turn) ===
        curr_split_start_pos = curr
        # --- Part 2.1: Assistant prompt start ---
        # is_bos: True, is_eos: False
        block_ids = [self.bos_token_id] + user_ids
        packed_text_ids.extend(block_ids)
        packed_text_indexes.extend(range(curr, curr + len(block_ids)))
        curr += len(block_ids)
        
        num_total_images = len(all_frames)
        # --- Part 2.2: Vision ---
        packed_text_ids.extend([self.start_of_image])
        packed_text_indexes.append(curr)
        curr += 1
        packed_vit_token_indexes.extend(range(curr, curr + self.num_image_token * num_total_images))
        curr += self.num_image_token * num_total_images
        packed_text_ids.extend([self.end_of_image])
        packed_text_indexes.append(curr)
        curr += 1
        
        # --- Part 2.3: State ---
        packed_text_ids.extend([self.start_of_state])
        packed_text_indexes.append(curr)
        curr += 1
        packed_state_indexes.append(curr) # State occupies one token position
        curr += 1
        packed_text_ids.extend([self.end_of_state])
        packed_text_indexes.append(curr)
        curr += 1
        
        # --- Part 2.4: Instruction ---
        # is_bos: False, is_eos: True
        #block_ids = inst_ids + [self.eos_token_id]
        block_ids = inst_ids + [self.eos_token_id, self.newline_token_id]
        packed_text_ids.extend(block_ids)
        packed_text_indexes.extend(range(curr, curr + len(block_ids)))
        curr += len(block_ids)
        
        # Finalize Content Block
        curr_split_len = curr - curr_split_start_pos
        packed_position_ids.extend(range(curr_rope_id, curr_rope_id + curr_split_len))
        curr_rope_id += curr_split_len
        split_lens.append(curr_split_len)
        attn_modes.append("causal")

        # === Block 3: Action Block (also wrapped in an assistant turn) ===
        curr_split_start_pos = curr
        # --- Part 3.1: Assistant prompt start ---
        # is_bos: True, is_eos: False
        block_ids = [self.bos_token_id] + assistant_ids
        packed_text_ids.extend(block_ids)
        packed_text_indexes.extend(range(curr, curr + len(block_ids)))
        curr += len(block_ids)
        
        # --- Part 3.2: Action Placeholders ---
        packed_action_indexes.extend(range(curr, curr + self.action_token_num))
        curr += self.action_token_num

        # --- Part 3.3: Final EOS ---
        # is_bos: False, is_eos: True
        packed_text_ids.append(self.eos_token_id)
        packed_text_indexes.append(curr)
        curr += 1
        
        # Finalize Action Block
        curr_split_len = curr - curr_split_start_pos
        packed_position_ids.extend(range(curr_rope_id, curr_rope_id + curr_split_len))
        # curr_rope_id += curr_split_len # No need to update rope_id for the last block
        split_lens.append(curr_split_len)
        attn_modes.append("causal")

        sequence_length = curr
        BLOCK_SIZE = 128
        padding_len = (BLOCK_SIZE - (sequence_length % BLOCK_SIZE)) % BLOCK_SIZE
        
        sample_lens = [sequence_length]
        if padding_len > 0:
            split_lens.append(padding_len)
            attn_modes.append("causal")
            sample_lens.append(padding_len)

        return {
            "sequence_length": sequence_length,
            "packed_text_ids": torch.tensor(packed_text_ids, dtype=torch.long),
            "packed_text_indexes": torch.tensor(packed_text_indexes, dtype=torch.long),
            "sample_lens": sample_lens,
            "packed_position_ids": torch.tensor(packed_position_ids, dtype=torch.long),
            "split_lens": split_lens,
            "attn_modes": attn_modes,
            "packed_vit_tokens": pixel_values.to(dtype=torch.bfloat16),
            "packed_vit_token_indexes": torch.tensor(packed_vit_token_indexes, dtype=torch.long),
            "packed_action_indexes": torch.tensor(packed_action_indexes, dtype=torch.long),
            "padded_state": state_tensor.to(dtype=torch.bfloat16),
            "packed_state_indexes": torch.tensor(packed_state_indexes, dtype=torch.long),
            "embodiment_ids": torch.tensor([31], dtype=torch.long),
        }

    def _check_is_batched(self, obs: Dict[str, Any]) -> bool:
        first_val = next(iter(obs.values()))
        if isinstance(first_val, np.ndarray):
            return first_val.ndim > 1 and ("state" in next(iter(obs.keys())) or "video" in next(iter(obs.keys())))
        if isinstance(first_val, list):
            return True
        return False
        
    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        return self.data_config.modality_config()