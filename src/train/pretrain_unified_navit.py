import logging
import os
import gc
import yaml
import warnings
import pytz
import functools
from time import time
from copy import deepcopy
from datetime import timedelta
from functools import partial
from dataclasses import dataclass, field
from typing import Optional, List
from PIL import Image, ImageFile, PngImagePlugin
import json
import pickle as pkl
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

import torch
import torch.distributed as dist
from transformers import HfArgumentParser, TrainingArguments, set_seed
from transformers.optimization import (
    get_cosine_with_min_lr_schedule_with_warmup,
    get_constant_schedule_with_warmup)
from torch.utils.data import DataLoader
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from src.dataset.base_dataset import PackedDataset, collate_wrapper, RobotDatasetConfig
from src.train.train_utils import create_logger
from src.model.beingvla import BeingHConfig, BeingH
from src.train.train_utils import loading_ckpt_from_pretrained, add_special_tokens, create_logger, get_latest_ckpt
from src.train.fsdp_utils import (
    FSDPCheckpoint, FSDPConfig, grad_checkpoint_check_fn, fsdp_wrapper, 
    fsdp_ema_setup, fsdp_ema_update,
)

IGNORE_INDEX = -100
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

os.environ['TOKENIZERS_PARALLELISM'] = 'true'

@dataclass
class ModelArguments:
    """
    Arguments for specifying model, tokenizer, and configurations.
    """
    # Bagel setting
    mllm_path: str = field(
        default="",
        metadata={"help": "Path of the pretrained MLLM model."}
    )
    vit_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )
    llm_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )
    expert_path: Optional[str] = field(
        default=None,
        metadata={'help': 'Path to a pretrained model (local or from huggingface.co/models).'}
    )
    connector_arch: Optional[str] = field(
        default="internvl_connector",
        metadata={'help': 'connector name for MLLM.'}
    )
    layer_module: str = field(
        default="Qwen2MoTDecoderLayer",
        metadata={"help": "Python class name of the decoder layer to instantiate."}
    )
    llm_qk_norm: bool = field(
        default=True,
        metadata={"help": "Enable QK LayerNorm (qk_norm) inside the attention blocks."}
    )
    tie_word_embeddings: bool = field(
        default=False,
        metadata={"help": "Share input and output word embeddings (tied embeddings)."}
    )
    vision_select_layer: int = field(
        default=-1,
        metadata={'help': 'Specify the layer of ViT feature map to use. Default is -1 for the last layer.'},
    )
    grad_checkpoint: bool = field(
        default=False,
        metadata={'help': 'Set to True to use gradient checkpointing. Default is True.'},
    )
    use_fast_tokenizer: bool = field(
        default=False,
        metadata={'help': 'Set to True to use the fast mode of the tokenizer.'}
    )
    attn_mode: str = field(
        default="causal",
        metadata={'help': 'Set the attention mode (causal/full/noise).'}
    )

    # For VLA
    gen_action_type: str = field(
        default="prop_hidden", metadata={'help': 'Set generation action hidden state'}
    )
    layer_select_for_action: int = field(
        default=-1, metadata={'help': 'layer_select_for_action'}
    )
    action_token_num: int = field(
        default=16, metadata={'help': 'action_token_num'}
    )
    k_token_one_action: int = field(
        default=1, metadata={'help': 'k_token_one_action'}
    )
    learnable_action_query: bool = field(
        default=False, metadata={'help': 'learnable_action_query'}
    )
    bid_attn: bool = field(
        default=False, metadata={'help': 'bid_attn'}
    )
    use_features: str = field(
        default="raw_features", metadata={'help': 'use_features'}
    )
    use_vlln: bool = field(default=True, metadata={'help': 'use_vlln'})
    num_inference_timesteps: int = field(
        default=4, metadata={'help': 'num_inference_timesteps'}
    )
    use_expert: bool = field(
        default=True, metadata={'help': 'Use Expert'}
    )
    use_flow_matching: bool = field(
        default=False, metadata={'help': 'Use Flow Matching'}
    )
    max_view_num: int = field(
        default=-1,
        metadata={"help": "max image view we use for robot control episodes"}
    )
    use_fixed_view: bool = field(
        default=False,
        metadata={"help": "whether to use ego view only"}
    )
    max_state_dim: int = field(default=64, metadata={'help': 'max_state_dim'})
    max_action_dim: int = field(default=32, metadata={'help': 'max_action_dim'})

    from_scratch: bool = field(
        default=False,
        metadata={"help": "exper from scratch"}
    )

    action_chunk_length: int = field(default=16, metadata={'help': 'action chunk.'})

    target_task_ids: List[int] = field(
        default_factory=list,
        metadata={
            'help': (
                'A list of specific task IDs to use for training. '
                'If not provided, all available tasks in the dataset will be used. '
                'Example usage: --target_task_ids 0 5 10'
            )
        }
    )
    # moe
    num_experts: int = field(
        default=5, metadata={'help': 'number of moe expert'}
    )

    num_experts_per_tok: int = field(
        default=2, metadata={'help': 'number of moe expert per tok'}
    )
    moe_layer_ids: str = field(
        default="", metadata={'help': 'moe layer ids in expert decoder, noting that idx starting from last layer! [::-1]'}
    )

@dataclass
class DataTrainingArguments:
    """
    Arguments for specifying data input for training and evaluation.
    """
    dataset_config_file: str = field(
        default="data/configs/example.yaml",
        metadata={"help": "YAML file specifying dataset groups, weights, and preprocessing rules."}
    )
    max_seq_length: int = field(
        default=8192,
        metadata={
            'help': (
                'The maximum total input sequence length after tokenization. Sequences longer '
                'than this will be truncated, sequences shorter will be padded.'
            )
        },
    )
    prompt_template: str = field(
        default="long", metadata={'help': 'prompt_template'}
    )
    down_sample_ratio: float = field(
        default=0.5,
        metadata={'help': 'Set the desired down-sampling ratio for the image. Default is 0.5.'},
    )
    conv_style: str = field(
        default='internlm2-chat', metadata={'help': 'Prompt style for a conversation.'}
    )
    use_data_resampling: bool = field(
        default=False,
        metadata={'help': 'Set to True to use data resampling. Default is False.'},
    )
    force_image_size: int = field(
        default=448,
        metadata={'help': 'Set the desired size for the image. Default is 448.'},
    )
    num_images_expected: int = field(
        default=40,
        metadata={'help': 'The maximum number of images per packed sample. Default is 40.'},
    )
    max_packed_tokens: int = field(
        default=8192,
        metadata={'help': 'The required token length of per packed sample. Default is 8192.'},
    )

    eval_result_dir: str = field(
        default='results',
        metadata={'help': 'The directory to save evaluation results.'},
    )
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "How many batches each DataLoader worker pre-loads in advance."}
    )
    
    vit_dropout_prob: float = field(
        default=0.,
        metadata={"help": "Probability of dropping ViT visual features during training for robotic tasks."}
    )
    state_dropout_prob: float = field(
        default=0.,
        metadata={"help": "Probability of dropping state features during training for robotic tasks."}
    )

    override_stats_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a pre-computed, structured statistics JSON file to override automatic calculation."}
    )

    action_representation: str = field(
        default="world_delta",
        metadata={'help': 'Action Representation Transfer'}
    )
    is_relative: bool = field(
        default=False,
        metadata={'help': 'Use relative action or not'},
    )
    

@dataclass
class TrainingArguments(TrainingArguments):
    # --- reporting frequency ---
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of background workers for the PyTorch DataLoader."}
    )
    copy_init_moe: bool = field(
        default=True,
        metadata={"help": "Duplicate initial MoE experts so each has identical initialisation."}
    )
    expected_num_tokens: int = field(
        default=32768,
        metadata={"help": "Soft target token count; yield the batch once it reaches or exceeds this size."}
    )
    max_num_tokens_per_sample: int = field(
        default=8192,
        metadata={"help": "Maximum tokens allowed in one raw sample; longer samples are skipped."}
    )
    max_num_tokens: int = field(
        default=32768,
        metadata={"help": "Hard limit on tokens in a packed batch; flush if adding a sample would exceed it."}
    )
    prefer_buffer_before: int = field(
        default=16384,
        metadata={"help": "While batch length is below this, pop from the overflow buffer before new sampling."}
    )
    max_buffer_size: int = field(
        default=50,
        metadata={"help": "Maximum number of oversized samples kept in the overflow buffer."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."}
    )
    peak_device_tflops: float = field(
        default=0.0,
        metadata={"help": "Per-GPU peak BF16 TFLOPs used to compute MFU; leave at 0 to auto-detect."}
    )

    # --- optimization & scheduler ---
    beta1: float = field(
        default=0.9,
        metadata={"help": "AdamW β₁ coefficient."}
    )
    beta2: float = field(
        default=0.999,
        metadata={"help": "AdamW β₂ coefficient."}
    )
    eps: float = field(
        default=1e-8,
        metadata={"help": "AdamW ε for numerical stability."}
    )
    use_ema_update: bool = field(
        default=False,
        metadata={"help": "Enable ema model training."}
    )
    ema: float = field(
        default=0.9999,
        metadata={"help": "Decay rate for the exponential moving average of model weights."}
    )
    warmup_steps: int = field(
        default=2000,
        metadata={"help": "Linear warm-up steps before applying the main LR schedule."}
    )
    warmup_steps: int = field(
        default=2000,
        metadata={"help": "Linear warm-up steps before applying the main LR schedule."}
    )
    lr_scheduler: str = field(
        default="cosine",
        metadata={"help": "Type of LR schedule: 'constant' or 'cosine'."}
    )
    min_lr: float = field(
        default=1e-7,
        metadata={"help": "Minimum learning rate for cosine schedule (ignored for constant)."}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Gradient clipping threshold (L2 norm)."}
    )

    # --- distributed training / FSDP ---
    use_gradient_checkpoint: bool = field(
        default=False,
        metadata={"help": "Enable gradient checkpointing, will slow down training speed."}
    )
    num_replicate: int = field(
        default=1,
        metadata={"help": "Number of model replicas per GPU rank for tensor parallelism."}
    )
    num_shard: int = field(
        default=8,
        metadata={"help": "Number of parameter shards when using FSDP HYBRID_SHARD."}
    )
    shard_mode: str = field(
        default="partial",
        metadata={"help": "whether to wrapper the main part as FSDP layer (YES when shard_mode='all'), wrapper vision when shard_mode='partial', wrapper MLP only when = 'minor'"}
    )
    sharding_strategy: str = field(
        default="SHARD_GRAD_OP",
        metadata={"help": "FSDP sharding strategy: FULL_SHARD, SHARD_GRAD_OP, HYBRID_SHARD, etc."}
    )
    backward_prefetch: str = field(
        default="BACKWARD_PRE",
        metadata={"help": "FSDP backward prefetch strategy (BACKWARD_PRE or NO_PREFETCH)."}
    )
    cpu_offload: bool = field(
        default=False,
        metadata={"help": "Enable FSDP parameter offload to CPU."}
    )

    # --- module freezing ---
    freeze_mllm: bool = field(
        default=False,
        metadata={"help": "Keep the entire vlm model weights fixed (no gradient updates)."}
    )
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Keep language-model weights fixed (no gradient updates)."}
    )
    freeze_vit: bool = field(
        default=False,
        metadata={"help": "Keep ViT weights fixed during training."}
    )
    freeze_vit_mlp: bool = field(
        default=True,
        metadata={"help": "Keep ViT MLP weights fixed during training."
                  "It will be used only when freeze_mllm or freeze_vit is True"
                  "so default it is True (allow mllm or vit to be entirely frozen by default)"}
    )

    auto_resume: bool = field(
        default=False,
        metadata={"help": "Automatically pick up the latest checkpoint found in checkpoint_dir."}
    )
    resume_from: str = field(
        default=None,
        metadata={"help": "Explicit checkpoint path to resume from (overrides auto_resume)." }
    )
    resume_model_only: bool = field(
        default=False,
        metadata={"help": "Load only model weights, ignoring optimizer/scheduler states."}
    )
    finetune_from_ema: bool = field(
        default=False,
        metadata={"help": "When resume_model_only=True, load the EMA (exponential moving average) weights instead of raw weights."}
    )
    finetune_from_hf: bool = field(
        default=False,
        metadata={"help": "Whether finetune from HugginFace model."}
    )
    optimize_motion_space_rate: float = field(
        default=0.0,
        metadata={
            'help': 'Set a rate for optimization limited in the motion space. Default is 0.0, which means no such optimization.'
        },
    )
    logging_dir: str = field(
        default="results/tensorboard",
        metadata={"help": "tensorboard project dir" }
    )
    

def save_dataset_metadata(train_dataset, training_args, dataset_meta, logger):
    """
    Saves the metadata of the training dataset(s) to a JSON file.
    This function can handle raw datasets, or datasets wrapped in a ConcatDataset.

    Supports three formats:
    1. Default (nested): Preserve individual sub-dataset statistics
    2. Optional (merged): Save merged statistics + individual variants
    3. NEW (hierarchical): Save 2-level hierarchical statistics (embodiment → task)
       with {dataset_name}_variants key for inference-time variant selection
    """
    output_dir = Path(training_args.output_dir)
    exp_cfg_dir = output_dir / "experiment_cfg"
    exp_cfg_dir.mkdir(parents=True, exist_ok=True)
    if dist.get_rank() != 0:
        return

    grouped_dataset_meta_list = list(dataset_meta.items())

    for idx, grouped_dataset in enumerate(train_dataset.grouped_datasets):
        grouped_dataset_name = grouped_dataset_meta_list[idx][0]
        if not hasattr(grouped_dataset, 'dataset_metadatas'):
            continue

        specific_metadatas = grouped_dataset.dataset_metadatas

        # Serialize individual sub-dataset metadatas
        serializable_metadatas = {
            sub_dataset_name: metadata_obj.model_dump(mode="json")
            for sub_dataset_name, metadata_obj in specific_metadatas.items()
        }

        metadata_filepath = exp_cfg_dir / f"{grouped_dataset_name}_metadata.json"
        metadata_json = {}

        if os.path.exists(metadata_filepath):
            try:
                with open(metadata_filepath, "r") as f:
                    metadata_json = json.load(f)
            except json.JSONDecodeError:
                logger.info(f"Warning: Could not decode existing metadata file at {metadata_filepath}.")

        # Check for hierarchical stats or stats_sources (new format)
        has_hierarchical_stats = (
            hasattr(grouped_dataset, 'hierarchical_stats') and
            grouped_dataset.hierarchical_stats is not None
        )
        has_stats_sources = (
            hasattr(grouped_dataset, 'stats_sources') and
            grouped_dataset.stats_sources
        )

        if has_hierarchical_stats:
            # NEW: Save hierarchical metadata
            logger.info(f"Saving hierarchical metadata for '{grouped_dataset_name}'")

            hierarchical_stats = grouped_dataset.hierarchical_stats
            grouping_structure = getattr(grouped_dataset, 'grouping_structure', {})

            # Get merged metadata (use first dataset's modalities as template)
            merged_metadata = list(specific_metadatas.values())[0]

            # Build hierarchical metadata structure
            metadata_json.update({
                grouped_dataset_name: {
                    "statistics": hierarchical_stats['total']['statistics'],
                    "modalities": merged_metadata.modalities.model_dump(mode="json") if hasattr(merged_metadata, 'modalities') else {},
                    "embodiment_tag": getattr(merged_metadata, 'embodiment_tag', 'multi_embodiment'),
                    "hierarchical_stats": hierarchical_stats,
                    "grouping_structure": grouping_structure
                }
            })

            logger.info(f"✓ Hierarchical metadata saved:")
            logger.info(f"  - Total datasets: {hierarchical_stats['total']['dataset_count']}")
            logger.info(f"  - Embodiment groups: {list(hierarchical_stats['embodiment_groups'].keys())}")
            logger.info(f"  - Task datasets: {len(hierarchical_stats['task_datasets'])}")

        elif has_stats_sources:
            # NEW: Save hierarchical stats metadata (Level 1 + Level 2)
            logger.info(f"Saving hierarchical stats metadata for '{grouped_dataset_name}'")

            from configs.dataset_info import DATASET_INFO

            stats_sources = grouped_dataset.stats_sources
            stats_level = getattr(grouped_dataset, 'stats_level', 'auto')

            # === Step 1: Collect embodiment information ===
            embodiment_groups = {}  # {embodiment_name: [sub_names]}
            embodiment_stats_paths = {}  # {embodiment_name: stats_path}
            embodiment_tags = {}  # {embodiment_name: embodiment_tag}

            # Define priority order for registry search (prefer uni_posttrain for hierarchical datasets)
            REGISTRY_PRIORITY = ['uni_posttrain']

            for sub_name in specific_metadatas.keys():
                # Find embodiment info from DATASET_INFO with priority search
                matched_registry = None
                dataset_meta_info = None

                # First, try priority registries (e.g., uni_posttrain for hierarchical structure)
                for priority_reg in REGISTRY_PRIORITY:
                    if priority_reg in DATASET_INFO:
                        registry_datasets = DATASET_INFO[priority_reg]
                        if isinstance(registry_datasets, dict) and sub_name in registry_datasets:
                            matched_registry = priority_reg
                            dataset_meta_info = registry_datasets[sub_name]
                            break

                # If not found in priority registries, search all registries
                if not dataset_meta_info:
                    for registry_name, registry_datasets in DATASET_INFO.items():
                        if isinstance(registry_datasets, dict) and sub_name in registry_datasets:
                            matched_registry = registry_name
                            dataset_meta_info = registry_datasets[sub_name]
                            break

                # Process embodiment info if found
                if dataset_meta_info:
                    embodiment_name = dataset_meta_info.get('embodiment')
                    embodiment_tag = dataset_meta_info.get('embodiment_tag')  # Get embodiment_tag from config

                    if embodiment_name:
                        embodiment_groups.setdefault(embodiment_name, []).append(sub_name)

                        # Store embodiment_tag mapping
                        if embodiment_tag:
                            embodiment_tags[embodiment_name] = embodiment_tag

                        # Derive embodiment-level stats path from task-level path
                        task_stats_path = stats_sources.get(sub_name)
                        if task_stats_path:
                            # From: /posttrain/{embodiment}/{subtask}/meta/stats.json
                            # To:   /posttrain/{embodiment}/meta/stats.json
                            embodiment_stats_path = Path(task_stats_path).parent.parent.parent / "meta" / "stats.json"
                            if embodiment_stats_path.exists():
                                embodiment_stats_paths[embodiment_name] = str(embodiment_stats_path)

            # === Step 2: Build variants (Level 1 + Level 2) ===
            variants = {}

            # Add Level 1: Task-specific variants (directly from training)
            for sub_name, meta in specific_metadatas.items():
                variants[sub_name] = {
                    **meta.model_dump(mode="json"),
                    "stats_path": stats_sources.get(sub_name, "unknown"),
                    "stats_level": "task"
                }

            # Add Level 2: Embodiment-merged variants
            for embodiment_name, embodiment_stats_path in embodiment_stats_paths.items():
                try:
                    # Load embodiment-level stats from disk (raw format)
                    with open(embodiment_stats_path, 'r') as f:
                        embodiment_stats_raw = json.load(f)

                    # Use first subtask as template for modalities and statistics structure
                    subtask_names = embodiment_groups[embodiment_name]
                    template_meta = specific_metadatas[subtask_names[0]]

                    embodiment_statistics = template_meta.statistics.model_dump(mode="json")

                    # Get embodiment_tag from mapping (use template's tag if not found)
                    embodiment_tag_value = embodiment_tags.get(embodiment_name, template_meta.embodiment_tag.value)

                    variants[embodiment_name] = {
                        "statistics": embodiment_statistics,  # Template structure for schema compatibility
                        "modalities": template_meta.modalities.model_dump(mode="json"),
                        "embodiment_tag": embodiment_tag_value,  # Use actual embodiment tag from config
                        "stats_path": embodiment_stats_path,  # Actual embodiment stats loaded from here
                        "stats_level": "embodiment",
                        "merged_from": subtask_names
                    }

                    logger.info(f"  ✓ Level 2 (embodiment): {embodiment_name}")
                    logger.info(f"    Merged from: {subtask_names}")

                except Exception as e:
                    logger.warning(f"  ⚠ Failed to load embodiment stats for {embodiment_name}: {e}")

            # === Step 3: Set top-level default (first variant for backward compatibility) ===
            first_variant_name = list(specific_metadatas.keys())[0]
            first_variant_meta = specific_metadatas[first_variant_name]

            metadata_json.update({
                grouped_dataset_name: {
                    **first_variant_meta.model_dump(mode="json"),
                    "default_variant": first_variant_name,
                    "stats_level": stats_level,
                },
                f"{grouped_dataset_name}_variants": variants
            })

            logger.info(f"✓ Hierarchical stats saved:")
            logger.info(f"  - Default: {first_variant_name}")
            logger.info(f"  - Level 1 (task): {list(specific_metadatas.keys())}")
            logger.info(f"  - Level 2 (embodiment): {list(embodiment_stats_paths.keys())}")
            logger.info(f"  - Total: {len(variants)} variants")

        else:
            # Legacy formats
            save_merged = getattr(training_args, 'save_merged_metadata', False)

            if save_merged:
                from copy import deepcopy
                import numpy as np

                # Merge statistics
                merged_metadata = deepcopy(list(specific_metadatas.values())[0])

                # Get all modality keys (state, action, etc.)
                statistics_dict = vars(merged_metadata.statistics) if hasattr(merged_metadata.statistics, '__dict__') else {}

                for modality_key in statistics_dict.keys():
                    if modality_key.startswith('_'):
                        continue

                    modality_stats = getattr(merged_metadata.statistics, modality_key, None)
                    if modality_stats is None:
                        continue

                    # Get all feature keys (joint_position, etc.)
                    modality_stats_dict = vars(modality_stats) if hasattr(modality_stats, '__dict__') else {}

                    for feature_key in modality_stats_dict.keys():
                        if feature_key.startswith('_'):
                            continue
                        feature_stats = getattr(modality_stats, feature_key, None)
                        if feature_stats is None or not hasattr(feature_stats, 'min'):
                            continue

                        # Collect stats from all variants
                        all_mins, all_maxes = [], []
                        for metadata in specific_metadatas.values():
                            mod_stats = getattr(metadata.statistics, modality_key, None)
                            if mod_stats is None:
                                continue
                            feat_stats = getattr(mod_stats, feature_key, None)
                            if feat_stats is None:
                                continue
                            if hasattr(feat_stats, 'min') and feat_stats.min:
                                all_mins.append(np.array(feat_stats.min))
                            if hasattr(feat_stats, 'max') and feat_stats.max:
                                all_maxes.append(np.array(feat_stats.max))

                        # Merge: min of mins, max of maxes
                        if all_mins:
                            feature_stats.min = np.minimum.reduce(all_mins).tolist()
                        if all_maxes:
                            feature_stats.max = np.maximum.reduce(all_maxes).tolist()

                # Save merged + variants
                metadata_json.update({
                    grouped_dataset_name: merged_metadata.model_dump(mode="json"),
                    f"{grouped_dataset_name}_variants": serializable_metadatas
                })
                logger.info(f"Saved merged metadata + {len(specific_metadatas)} variant metadatas")
            else:
                # Default: Save individual sub-dataset metadatas (backward compatible)
                metadata_json.update({
                    grouped_dataset_name: serializable_metadatas
                })
                logger.info(f"Saved {len(specific_metadatas)} individual sub-dataset metadata(s)")

        with open(metadata_filepath, "w") as f:
            json.dump(metadata_json, f, indent=4)
        logger.info(f"Successfully saved dataset metadata to {metadata_filepath}")


def main():
    dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = dist.get_rank() % torch.cuda.device_count()
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    world_size = dist.get_world_size()

    logger = create_logger(training_args.output_dir, dist.get_rank()) \
                if dist.get_rank() == 0 else create_logger(None, dist.get_rank())

    if "stage" in training_args.output_dir:
        model_name, stage = training_args.output_dir.split("/")[-2:]
        checkpoint_name = "_".join([model_name, stage])
    else:
        checkpoint_name = training_args.output_dir.split("/")[-1]
    
    tz = pytz.timezone('Asia/Shanghai')
    tb_writer = SummaryWriter(log_dir=f'{training_args.logging_dir}/{datetime.now(tz).strftime(f"%Y-%m-%d-%H_{checkpoint_name}")}') if dist.get_rank() == 0 else None

    set_seed(training_args.seed)
    
    if training_args.auto_resume:
        resume_from = get_latest_ckpt(training_args.output_dir)
        if resume_from is None:
            resume_from = training_args.resume_from
            resume_model_only = training_args.resume_model_only
            if resume_model_only:
                finetune_from_ema = training_args.finetune_from_ema
            else:
                finetune_from_ema = False
        else:
            resume_model_only = False
            finetune_from_ema = False
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only
        if resume_model_only:
            finetune_from_ema = training_args.finetune_from_ema
        else:
            finetune_from_ema = False

    language_model, vit_model, connector, llm_config, vit_config, Tokenizer, mllm_layer_names = loading_ckpt_from_pretrained(model_args, logger)
    logger.info(llm_config)
    logger.info(vit_config)

    # Setup tokenizer for model:
    tokenizer_path = model_args.mllm_path if model_args.mllm_path else model_args.llm_path
    tokenizer = Tokenizer.from_pretrained(tokenizer_path)  
    tokenizer.tokenizer_path = tokenizer_path
    tokenizer.model_max_length = data_args.max_seq_length
    tokenizer, new_token_ids, num_new_tokens, action_tokens = \
        add_special_tokens(tokenizer, model_args)
    num_old_tokens = len(tokenizer) - num_new_tokens
    tokenizer.padding_side = "left"  # it's better for motion generation
    logger.info(f"padding side: {tokenizer.padding_side}")
    logger.info(f"truncation side: {tokenizer.truncation_side}")

    if model_args.use_flow_matching:
        if model_args.action_token_num != model_args.action_chunk_length:
            logger.warning(
                f"[Flow Matching] action_token_num ({model_args.action_token_num}) != "
                f"action_chunk_length ({model_args.action_chunk_length}). "
                f"Overriding action_token_num to {model_args.action_chunk_length}."
            )
            model_args.action_token_num = model_args.action_chunk_length
        logger.info(f"[Flow Matching] action_token_num = action_chunk_length = {model_args.action_token_num}")

    config = BeingHConfig(
        llm_config=llm_config,
        vit_config=vit_config,
        connector_arch=model_args.connector_arch,
        # internvl
        template = data_args.conv_style,
        downsample_ratio = data_args.down_sample_ratio,
        force_image_size=data_args.force_image_size,
        select_layer = model_args.vision_select_layer,
        # action
        gen_action_type=model_args.gen_action_type,
        max_state_dim=model_args.max_state_dim,
        max_action_dim=model_args.max_action_dim,
        action_chunk_length=model_args.action_chunk_length,  # CRITICAL: Must match data loader!
        layer_select_for_action=model_args.layer_select_for_action,
        action_token_num=model_args.action_token_num,
        k_token_one_action=model_args.k_token_one_action,
        learnable_action_query=model_args.learnable_action_query,
        bid_attn=model_args.bid_attn,
        use_features=model_args.use_features,
        use_vlln=model_args.use_vlln,
        num_inference_timesteps=model_args.num_inference_timesteps,
        prompt_template=data_args.prompt_template,
        use_expert=model_args.use_expert,
        use_flow_matching=model_args.use_flow_matching,
        attn_mode=model_args.attn_mode,
    )
    config.llm_config._attn_implementation = 'flash_attention_2'
    config.prop_context_token_id = new_token_ids['prop_context_token_id']
    config.action_token_ids = new_token_ids['action_token_ids']
    config.img_context_token_id = new_token_ids['img_context_token_id']

    model = BeingH(language_model, vit_model, connector, config)
    
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        output_embeddings = model.language_model.get_output_embeddings().weight.data
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings[-num_new_tokens:] = output_embeddings_avg
        
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    logger.info(f"Set prop_context_token_id to {model.prop_context_token_id}")
    logger.info(f"Set action_token_ids for {len(model.action_token_ids)} tokens.")
    
    for name, param in model.named_parameters():
        if param.requires_grad:  # We usually only care about trainable parameters
            if torch.isnan(param.data).any():
                breakpoint()
    
    logger.info(f'model.config.vision_config.image_size: {model.config.vit_config.image_size}')
    if model.config.vit_config.image_size != data_args.force_image_size:
        logger.info(f'Resizing position embedding from '
                    f'{model.config.vit_config.image_size} '
                    f'to {data_args.force_image_size}...')
        patch_size = model.config.vit_config.patch_size
        model.vit_model.resize_pos_embeddings(old_size=model.config.vit_config.image_size,
                                                new_size=data_args.force_image_size,
                                                patch_size=patch_size)
        model.config.vit_config.image_size = data_args.force_image_size
    model.config.force_image_size = data_args.force_image_size
    
    model.language_model.config.use_cache = False
    model.vit_model.gradient_checkpointing = True
    model.vit_model.encoder.gradient_checkpointing = True
    if model_args.grad_checkpoint:
        model.language_model._set_gradient_checkpointing()
    
    """building dataset"""
    with open(data_args.dataset_config_file, "r") as stream:
        dataset_meta = yaml.safe_load(stream)
    
    robot_dataset_config = RobotDatasetConfig(
        max_view_num=model_args.max_view_num,
        use_fixed_view=model_args.use_fixed_view,
        gen_action_type=model_args.gen_action_type,
        max_action_dim=model_args.max_action_dim,
        max_state_dim=model_args.max_state_dim,
        action_chunk_length=model_args.action_chunk_length,
        action_tokens=action_tokens,
        is_relative=data_args.is_relative,
        action_representation=data_args.action_representation,
        prompt_template=data_args.prompt_template,
        vit_dropout_prob=data_args.vit_dropout_prob,
        state_dropout_prob = data_args.state_dropout_prob,
        override_stats_path = data_args.override_stats_path
    )
    
    train_dataset = PackedDataset(
        tokenizer=tokenizer,
        template_name=data_args.conv_style,
        grouped_dataset_meta=dataset_meta,
        robot_config=robot_dataset_config,
        special_tokens=new_token_ids,
        force_image_size=data_args.force_image_size,
        img_patch_size=config.vit_config.patch_size,
        img_downsample_ratio=data_args.down_sample_ratio,
        expected_num_tokens=training_args.expected_num_tokens,
        max_num_tokens_per_sample=training_args.max_num_tokens_per_sample,
        max_num_tokens=training_args.max_num_tokens,
        max_buffer_size=training_args.max_buffer_size,
        prefer_buffer_before=training_args.prefer_buffer_before,
        attn_mode=model_args.attn_mode,
        local_rank=dist.get_rank(),
        world_size=world_size,
        num_workers=training_args.num_workers,
        is_train=True,
        logger=logger,
    )

    if training_args.freeze_mllm:
        """only active expert, action and state parameters"""
        for name, param in model.named_parameters():
            if name in mllm_layer_names:
                param.requires_grad = False
            #if "vit_model" in name:
            #    breakpoint()
            if "connector" in name and training_args.freeze_vit_mlp:
                param.requires_grad = False

        model.vit_model.eval()
        
    if training_args.freeze_llm:
        model.language_model.eval()
        for param in model.language_model.parameters():
            param.requires_grad = False
        
        if model.gen_action_type == "action_token":
            logger.info("...selectively unfreezing NEW token embeddings using a gradient hook.")
            
            input_embeddings = model.language_model.get_input_embeddings()
            input_embeddings_weight = input_embeddings.weight

            input_embeddings_weight.requires_grad = True
            def selective_grad_hook(grad):
                grad_mask = torch.zeros_like(grad) 
                grad_mask[num_old_tokens:] = 1.0
                return grad * grad_mask#.to(grad)

            input_embeddings_weight.register_hook(selective_grad_hook)
            
            logger.info(f"Registered hook on embedding weights. Only indices from {num_old_tokens} onwards will be updated.")

    if training_args.freeze_vit:
        model.vit_model.eval()
        for param in model.vit_model.parameters():
            param.requires_grad = False

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total model parameters: {total_params / 1_000_000:.2f} M")
    logger.info(f"Trainable model parameters: {trainable_params / 1_000_000:.2f} M")
    logger.info(f"Trainable percentage: {100 * trainable_params / total_params:.2f} %")
    
    trainable_keys = [k for k, v in model.named_parameters() if v.requires_grad]
    logger.info("\n--- Checking `action_decoder` (Action Head) specifically ---")
    
    if hasattr(model, 'action_decoder'):
        action_head_trainable = sum(p.numel() for p in model.action_decoder.parameters() if p.requires_grad)
        if action_head_trainable > 0:
            logger.info(f"✅ `action_decoder` has {action_head_trainable / 1_000_000:.2f} M trainable parameters.")
        else:
            logger.info(f"❌ `action_decoder` IS COMPLETELY FROZEN. No parameters have requires_grad=True.")
            
    logger.info("="*50 + "\n")

    save_dataset_metadata(train_dataset, training_args, dataset_meta, logger)

    train_loader = DataLoader(
        train_dataset,
        batch_size=1, # batch size is 1 packed dataset
        num_workers=training_args.num_workers,
        pin_memory=True,
        collate_fn=collate_wrapper(),
        drop_last=True,
        prefetch_factor=data_args.prefetch_factor if training_args.num_workers>0 else None,
        persistent_workers=True if training_args.num_workers>0 else False,
        multiprocessing_context='fork' if training_args.num_workers > 0 else None,
    )

    fsdp_config = FSDPConfig(
        sharding_strategy=training_args.sharding_strategy,
        backward_prefetch=training_args.backward_prefetch,
        cpu_offload=training_args.cpu_offload,
        num_replicate=training_args.num_replicate,
        num_shard=training_args.num_shard,
        #activation_checkpointing=False,
    )
    ema_model = deepcopy(model) if training_args.use_ema_update else None
    model, ema_model = FSDPCheckpoint.try_load_ckpt(
        resume_from, logger, model, ema_model, resume_from_ema=finetune_from_ema
    )
    ema_model = fsdp_ema_setup(ema_model, fsdp_config, shard_mode=training_args.shard_mode) if ema_model else ema_model
    fsdp_model = fsdp_wrapper(model, fsdp_config, training_args.shard_mode)
    
    if training_args.use_gradient_checkpoint:
        check_fn = partial(grad_checkpoint_check_fn, shard_mode=training_args.shard_mode)
        apply_activation_checkpointing(
            fsdp_model, 
            checkpoint_wrapper_fn=functools.partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ), 
            check_fn=check_fn
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=training_args.learning_rate, 
        betas=(training_args.beta1, training_args.beta2), 
        eps=training_args.eps, 
        weight_decay=training_args.weight_decay,
        #fused=True
    )
    warmup_steps = min(training_args.max_steps*training_args.warmup_ratio, training_args.warmup_steps)
    
    if training_args.lr_scheduler == 'cosine':
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=training_args.max_steps,
                min_lr=training_args.min_lr,
            )
    elif training_args.lr_scheduler == 'constant':
        scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=training_args.warmup_steps
        )
    else:
        raise ValueError
    
    # maybe resume optimizer, scheduler, and train_steps
    if resume_model_only:
        train_step = 0
    else:
        optimizer, scheduler, train_step = FSDPCheckpoint.try_load_train_state(
            resume_from, optimizer, scheduler, fsdp_config, 
        )

    fsdp_model.train()
    if ema_model:
        ema_model.eval()

    logger.info(f"Training for {training_args.max_steps} steps, starting at {train_step}...")
    loop_start_time = time() 
    optimizer.zero_grad()
    total_norm = torch.tensor(0.0, device=device)

    #set_seed(training_args.seed)
    if not os.path.exists("configs/rng_state.pkl"):
        rng_state = {'torch_cpu': torch.get_rng_state(),'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        with open("configs/rng_state.pkl", 'wb') as f:
            pkl.dump(rng_state, f)
    else:
        rng_state = pkl.load(open("configs/rng_state.pkl", "rb"))
        torch.set_rng_state(rng_state['torch_cpu'])
        torch.cuda.set_rng_state_all(rng_state['torch_cuda'])

    for micro_step, data in enumerate(train_loader, start=0):
        curr_step = micro_step // training_args.gradient_accumulation_steps
        #print(curr_step)
        data = data.cuda(device).to_dict()
    
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            loss_dict = fsdp_model(**data)

            action_loss, und_loss = loss_dict['action_loss'], loss_dict['und_loss']

        loss = action_loss + und_loss
        loss = loss / training_args.gradient_accumulation_steps
        loss.backward()
        
        if (micro_step + 1) % training_args.gradient_accumulation_steps == 0:
            total_norm = fsdp_model.clip_grad_norm_(training_args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            if training_args.use_ema_update:
                fsdp_ema_update(ema_model, fsdp_model, decay=training_args.ema)
            optimizer.zero_grad()
            
            if curr_step>0 and curr_step % training_args.logging_steps==0:
                torch.cuda.synchronize()
                current_time = time()
                elapsed_time_total = current_time - loop_start_time
                avg_steps_per_sec = curr_step / elapsed_time_total if elapsed_time_total > 0 else 0
                remaining_steps = training_args.max_steps - curr_step
                estimated_remaining_seconds = remaining_steps / avg_steps_per_sec if avg_steps_per_sec > 0 else 0
                eta_str = str(timedelta(seconds=int(estimated_remaining_seconds)))
                elapsed_time_str = str(timedelta(seconds=int(elapsed_time_total)))
                avg_act_loss = torch.tensor(action_loss.item(), device=device)
                dist.all_reduce(avg_act_loss, op=dist.ReduceOp.SUM)
                avg_act_loss = avg_act_loss.item() / world_size

                avg_und_loss = torch.tensor(und_loss.item(), device=device)
                dist.all_reduce(avg_und_loss, op=dist.ReduceOp.SUM)
                avg_und_loss = avg_und_loss.item() / world_size

                mem_cache = torch.tensor(torch.cuda.max_memory_reserved() / 1024**2, device=device)
                dist.all_reduce(mem_cache, op=dist.ReduceOp.MAX)

                message = (f"step: {curr_step:07d}/{training_args.max_steps} | "
                        f"act_loss: {avg_act_loss:.4f} | "
                        f"und_loss: {avg_und_loss:.4f} | "
                        f"lr: {scheduler.get_last_lr()[0]:.2e} | "
                        f"steps/s: {avg_steps_per_sec:.2f} | "
                        f"ETA: {eta_str} | "
                        f"max_mem: {mem_cache.item():.0f}MB")

                if dist.get_rank() == 0:
                    logger.info(message)
            
                if curr_step % (training_args.logging_steps*10)==0 and dist.get_rank()==0:
                    message = (f"###########| elapsed_time: {elapsed_time_str}"
                            f"| num_und: {data['num_und_samples']*world_size}"
                            f"| num_gen: {data['num_gen_samples']*world_size}")
                    logger.info(message)

                if tb_writer is not None:
                    tb_writer.add_scalar('train/loss', action_loss, curr_step)
                    tb_writer.add_scalar('train/und_loss', und_loss, curr_step)
                    tb_writer.add_scalar('train/learning_rate', scheduler.get_last_lr()[0], curr_step)
                    tb_writer.add_scalar('train/grad_norm', total_norm, curr_step)

            if curr_step > 0 and curr_step % training_args.save_steps == 0:
                FSDPCheckpoint.fsdp_save_ckpt(
                    ckpt_dir=training_args.output_dir, 
                    train_steps=curr_step, 
                    model=fsdp_model, 
                    ema_model=ema_model, 
                    tokenizer=tokenizer,
                    optimizer=None, 
                    scheduler=None, 
                    fsdp_config=fsdp_config,
                    logger=logger,
                )
                # Clear CUDA cache and force garbage collection after checkpoint to free memory
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        if curr_step > training_args.max_steps:
            logger.info(f"Reached total_steps={training_args.max_steps}, stopping training.")
            break

    if curr_step > 0:        
        with FSDP.state_dict_type(
            fsdp_model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
        ):
            model_state_dict = fsdp_model.state_dict()
        
        if training_args.use_ema_update:
            with FSDP.state_dict_type(
                fsdp_model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            ):
                ema_state_dict = ema_model.state_dict()
               
        if dist.get_rank() == 0:
            if training_args.use_ema_update:
                logger.info("Saving ema model...")
                unwrapped_ema_model = ema_model.module
                unwrapped_ema_model.save_pretrained(
                    f"{training_args.output_dir}/ema",
                    state_dict=ema_state_dict,
                    safe_serialization=False 
                )
                tokenizer.save_pretrained(f"{training_args.output_dir}/ema")

            logger.info("Saving model...")
            unwrapped_model = fsdp_model.module
            unwrapped_model.save_pretrained(
                training_args.output_dir,
                state_dict=model_state_dict,
                safe_serialization=False 
            )
            
            logger.info(f"✓ Model saved to {training_args.output_dir}")
            if tb_writer is not None:
                tb_writer.close()
            tokenizer.save_pretrained(training_args.output_dir)
        
        gc.collect()
        dist.barrier()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info(f"Final checkpoint saved at step {curr_step}")
          
    logger.info("Done!")
    dist.destroy_process_group()

    
if __name__ == '__main__':
    main()
