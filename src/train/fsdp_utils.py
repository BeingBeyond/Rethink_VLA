# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import functools
import json
import os

import torch
import torch.distributed as dist
import torch.distributed.fsdp._traversal_utils as traversal_utils
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    CPUOffload,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from safetensors.torch import load_file, save_file

from src.model.llm.qwen3_navit import Qwen3DecoderLayer, Qwen3MoTDecoderLayer
from src.model.vit_model.internvit.modeling_intern_vit import InternVisionEncoderLayer, InternVisionModel
from src.model.layers import (
    ProprioProjector,
    SinusoidalPositionalEncoding,
    FlowMatchingHead,
    MLPResNetBlock,
    MLPResNet,
    InternVLConnector,
    SinusoidalPositionalEncoding,
    CategorySpecificLinear,
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
    SimpleMLP,
    ActionEncoder,
)


class FSDPConfig:
    def __init__(
        self,
        sharding_strategy, 
        backward_prefetch, 
        cpu_offload, 
        num_replicate,
        num_shard=8,
        activation_checkpointing=False
    ):
        self.sharding_strategy = sharding_strategy
        self.backward_prefetch = backward_prefetch
        self.cpu_offload = cpu_offload
        self.num_replicate = num_replicate
        self.num_shard = num_shard
        self.activation_checkpointing = activation_checkpointing


def fsdp_wrapper(original_model, fsdp_config, shard_mode="minor"):
    if fsdp_config.sharding_strategy == 'HYBRID_SHARD':
        device_mesh = init_device_mesh(
            "cuda", 
            mesh_shape=(fsdp_config.num_replicate, fsdp_config.num_shard),
            mesh_dim_names=("replicate", "shard")
        )
    else:
        device_mesh = None
    
    if shard_mode=="none":
        wrapper_cls = {}
    else: # minor
        wrapper_cls = {
                ProprioProjector,
                SinusoidalPositionalEncoding,
                FlowMatchingHead,
                MLPResNetBlock,
                MLPResNet,
                SinusoidalPositionalEncoding,
                CategorySpecificLinear,
                CategorySpecificMLP,
                MultiEmbodimentActionEncoder,
                SimpleMLP,
                ActionEncoder
                }
    
    if shard_mode in ["partial", "all"]:
        wrapper_cls = wrapper_cls | {
            InternVLConnector,
            InternVisionEncoderLayer,
            InternVisionModel,
        }
    if shard_mode=="all":
        wrapper_cls = wrapper_cls | {
            Qwen3DecoderLayer,
            Qwen3MoTDecoderLayer,
        }

    return FSDP(
        original_model,
        use_orig_params=True,
        auto_wrap_policy=functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=wrapper_cls,
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        device_id=dist.get_rank() % torch.cuda.device_count(),
        sharding_strategy=ShardingStrategy[fsdp_config.sharding_strategy],
        backward_prefetch=BackwardPrefetch[fsdp_config.backward_prefetch],
        cpu_offload=CPUOffload(offload_params=fsdp_config.cpu_offload),
        device_mesh=device_mesh,
    )


class FSDPCheckpoint:
    @staticmethod
    def fsdp_save_ckpt(
        ckpt_dir, 
        train_steps, 
        model, 
        ema_model, 
        tokenizer,
        optimizer, 
        scheduler, 
        fsdp_config,
        logger, 
    ):
        save_path = os.path.join(ckpt_dir, f"{train_steps:07d}")
        os.makedirs(save_path, exist_ok=True)
        logger.info(f"Saving checkpoint to {save_path}.")

        tokenizer.save_pretrained(save_path)
        
        if ema_model is not None:
            with FSDP.state_dict_type(
                ema_model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            ):
                ema_state_dict = ema_model.state_dict()
                if dist.get_rank() == 0:
                    save_file(ema_state_dict, os.path.join(save_path, "ema.safetensors"))

        with FSDP.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
        ):
            model_state_dict = model.state_dict()
            if dist.get_rank() == 0:
                
                config_dict = model.module.config.to_dict()
                with open(os.path.join(save_path, "config.json"), 'w', encoding='utf-8') as f:
                    json.dump(config_dict, f, indent=2, ensure_ascii=False)
                save_file(model_state_dict, os.path.join(save_path, "model.safetensors"))

        with FSDP.state_dict_type(model, StateDictType.LOCAL_STATE_DICT):
            if fsdp_config.sharding_strategy in ["FULL_SHARD", "SHARD_GRAD_OP"]:
                shard_index = dist.get_rank()
                total_shards = dist.get_world_size()
            elif fsdp_config.sharding_strategy == "HYBRID_SHARD":
                shard_index = dist.get_rank() % fsdp_config.num_shard
                total_shards = fsdp_config.num_shard
            else:
                raise NotImplementedError

            if optimizer is not None:
                optimizer_save_path = os.path.join(
                    save_path, f"optimizer.{shard_index:05d}-of-{total_shards:05d}.pt"
                )
                if fsdp_config.sharding_strategy in ["FULL_SHARD", "SHARD_GRAD_OP"]:
                    torch.save(optimizer.state_dict(), optimizer_save_path)
                elif fsdp_config.sharding_strategy == "HYBRID_SHARD":
                    if dist.get_rank() < fsdp_config.num_shard:
                        torch.save(optimizer.state_dict(), optimizer_save_path)
                else:
                    raise NotImplementedError

        if dist.get_rank() == 0 and scheduler is not None:
            torch.save(scheduler.state_dict(), os.path.join(save_path, "scheduler.pt"))

        dist.barrier()
        return

    @staticmethod
    def _remap_checkpoint_keys(model_state_dict, model, logger):
        """
        Remap checkpoint keys from Being-H-05 naming to Being-H-fix naming.

        Key mappings:
        - state_encoder.* -> proprio_encoder_robot.* (same SimpleMLP architecture)

        Note: action_context_encoder has no equivalent in Being-H-fix (will be ignored)
        Note: proprio_encoder (99-dim input) has no equivalent in Being-H-05 (random init)
        """
        current_state_dict = model.state_dict()
        remapped_keys = []

        # Define key mappings: old_prefix -> new_prefix
        key_mappings = {
            'state_encoder.': 'proprio_encoder_robot.',
            # action_context_encoder has no equivalent, so we don't map it
        }

        keys_to_process = list(model_state_dict.keys())

        for old_key in keys_to_process:
            for old_prefix, new_prefix in key_mappings.items():
                if old_key.startswith(old_prefix):
                    new_key = old_key.replace(old_prefix, new_prefix, 1)

                    # Only remap if the new key exists in the model and shapes match
                    if new_key in current_state_dict:
                        old_tensor = model_state_dict[old_key]
                        new_tensor = current_state_dict[new_key]

                        if old_tensor.shape == new_tensor.shape:
                            # Remap the key
                            model_state_dict[new_key] = model_state_dict.pop(old_key)
                            remapped_keys.append((old_key, new_key))
                            logger.info(f"  Remapped '{old_key}' -> '{new_key}'")
                        else:
                            logger.warning(f"  Cannot remap '{old_key}' -> '{new_key}': "
                                         f"shape mismatch {list(old_tensor.shape)} vs {list(new_tensor.shape)}")
                    break  # Only try one mapping per key

        if remapped_keys:
            logger.info(f"  Total remapped keys: {len(remapped_keys)}")

        return model_state_dict, remapped_keys

    @staticmethod
    def _handle_size_mismatch(model_state_dict, model, logger):
        """
        Handle size mismatches between checkpoint and current model.

        This function handles two types of mismatches:
        1. Token embeddings (embed_tokens, lm_head): Copy compatible vocab, random init new tokens
        2. Position embeddings: Skip and let the model's resize_pos_embeddings handle it later

        Returns: Modified state_dict with size-compatible tensors
        """
        current_state_dict = model.state_dict()
        skipped_keys = []
        resized_keys = []

        keys_to_process = list(model_state_dict.keys())

        for key in keys_to_process:
            if key not in current_state_dict:
                continue

            ckpt_tensor = model_state_dict[key]
            model_tensor = current_state_dict[key]

            if ckpt_tensor.shape == model_tensor.shape:
                continue

            # Position embeddings: skip and let resize happen later
            if 'position_embedding' in key or 'pos_embed' in key:
                logger.info(f"  Skipping position embedding '{key}': "
                           f"ckpt={list(ckpt_tensor.shape)} vs model={list(model_tensor.shape)}")
                model_state_dict.pop(key)
                skipped_keys.append(key)
                continue

            # Token embeddings (vocab size mismatch): copy what we can
            if 'embed_tokens' in key or 'lm_head' in key:
                ckpt_vocab, hidden = ckpt_tensor.shape
                model_vocab, _ = model_tensor.shape

                if hidden == model_tensor.shape[1]:  # Same hidden dim
                    # Copy min(ckpt_vocab, model_vocab) rows
                    min_vocab = min(ckpt_vocab, model_vocab)
                    new_tensor = model_tensor.clone()  # Start with model's init
                    new_tensor[:min_vocab] = ckpt_tensor[:min_vocab]
                    model_state_dict[key] = new_tensor

                    if model_vocab > ckpt_vocab:
                        logger.info(f"  Resized token embedding '{key}': "
                                   f"copied {min_vocab}/{model_vocab} tokens, "
                                   f"random init for {model_vocab - ckpt_vocab} new tokens")
                    else:
                        logger.info(f"  Truncated token embedding '{key}': "
                                   f"copied {min_vocab} tokens (ckpt had {ckpt_vocab})")
                    resized_keys.append(key)
                    continue

            # Other size mismatches: skip with warning
            logger.warning(f"  Size mismatch for '{key}': "
                          f"ckpt={list(ckpt_tensor.shape)} vs model={list(model_tensor.shape)}, skipping")
            model_state_dict.pop(key)
            skipped_keys.append(key)

        if skipped_keys:
            logger.info(f"  Total skipped due to size mismatch: {len(skipped_keys)} keys")
        if resized_keys:
            logger.info(f"  Total resized for compatibility: {len(resized_keys)} keys")

        return model_state_dict, skipped_keys, resized_keys

    @staticmethod
    def try_load_ckpt(resume_from, logger, model, ema_model=None, resume_from_ema=False):
        if resume_from is not None and os.path.exists(resume_from):
            logger.info(f"Loading checkpoint from {resume_from}.")
            if resume_from_ema:
                model_state_dict_path = os.path.join(resume_from, f"ema.safetensors")
            else:
                model_state_dict_path = os.path.join(resume_from, f"model.safetensors")
            model_state_dict = load_file(model_state_dict_path, device="cpu")

            logger.info("Remapping checkpoint keys for Being-H-05 -> Being-H-fix compatibility...")
            model_state_dict, remapped = FSDPCheckpoint._remap_checkpoint_keys(
                model_state_dict, model, logger
            )

            logger.info("Checking for size mismatches between checkpoint and model...")
            model_state_dict, skipped, resized = FSDPCheckpoint._handle_size_mismatch(
                model_state_dict, model, logger
            )

            # NOTE position embeds are fixed sinusoidal embeddings, so we can just pop it off,
            # which makes it easier to adapt to different resolutions.
            # model_state_dict.pop('latent_pos_embed.pos_embed')
            # model_state_dict.pop('vit_pos_embed.pos_embed')
            msg = model.load_state_dict(model_state_dict, strict=False)
            logger.info(msg)
            del model_state_dict

            if ema_model is not None:
                ema_state_dict_path = os.path.join(resume_from, f"ema.safetensors")
                if not os.path.exists(ema_state_dict_path):
                    logger.info(f"replicaing ema model from {model_state_dict_path}.")
                    ema_state_dict_path = model_state_dict_path
                ema_state_dict = load_file(ema_state_dict_path, device="cpu")

                # Step 1: Remap keys for EMA model
                logger.info("Remapping checkpoint keys for EMA model...")
                ema_state_dict, _ = FSDPCheckpoint._remap_checkpoint_keys(
                    ema_state_dict, ema_model, logger
                )

                # Step 2: Handle size mismatches for EMA model
                logger.info("Checking for size mismatches in EMA model...")
                ema_state_dict, _, _ = FSDPCheckpoint._handle_size_mismatch(
                    ema_state_dict, ema_model, logger
                )

                # NOTE position embeds are fixed sinusoidal embeddings, so we can just pop it off,
                # which makes it easier to adapt to different resolutions.
                # ema_state_dict.pop('latent_pos_embed.pos_embed')
                # ema_state_dict.pop('vit_pos_embed.pos_embed')
                msg = ema_model.load_state_dict(ema_state_dict, strict=False)
                logger.info(msg)
                del ema_state_dict
        else:
            logger.info(f"Training from scratch.")
        return model, ema_model

    @staticmethod
    def try_load_train_state(resume_from, optimizer, scheduler, fsdp_config):
        if resume_from is not None and os.path.exists(resume_from):
            if fsdp_config.sharding_strategy == "FULL_SHARD":
                shard_index = dist.get_rank()
                total_shards = dist.get_world_size()
            elif fsdp_config.sharding_strategy == "HYBRID_SHARD":
                shard_index = dist.get_rank() % fsdp_config.num_shard
                total_shards = fsdp_config.num_shard
            else:
                raise NotImplementedError

            optimizer_state_dict_path = os.path.join(
                resume_from, f"optimizer.{shard_index:05d}-of-{total_shards:05d}.pt"
            )
            optimizer_state_dict = torch.load(optimizer_state_dict_path, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(optimizer_state_dict)
            del optimizer_state_dict

            scheduler_state_dict_path = os.path.join(resume_from, "scheduler.pt")
            scheduler_state_dict = torch.load(scheduler_state_dict_path, weights_only=True, map_location="cpu")
            scheduler.load_state_dict(scheduler_state_dict)
            del scheduler_state_dict

            train_steps = int(os.path.basename(os.path.normpath(resume_from))) + 1
            """
            data_status = [
                {
                    dataset_name: {
                        worker_id: [parquet_idx, row_group_id, row_idx],
                    },
                },
            ]
            """
            data_status_path = os.path.join(resume_from, "data_status.pt")
            if os.path.exists(data_status_path):
                data_status = torch.load(data_status_path, weights_only=True, map_location="cpu")
                local_rank = dist.get_rank()
                if local_rank < len(data_status):
                    data_status = data_status[local_rank]
                else:
                    data_status = None
            else:
                data_status = None
        else:
            train_steps = 0

        return optimizer, scheduler, train_steps


def grad_checkpoint_check_fn(module, shard_mode="minor"):
    if shard_mode=="all":
        module_options = (
            Qwen3DecoderLayer, 
            Qwen3MoTDecoderLayer,
            InternVisionEncoderLayer,
            InternVLConnector,
            ProprioProjector, 
            CategorySpecificLinear,
            CategorySpecificMLP, 
            MultiEmbodimentActionEncoder
        )
    else:
        module_options = (
            InternVisionEncoderLayer,
            InternVLConnector,
            ProprioProjector, 
            CategorySpecificLinear,
            CategorySpecificMLP, 
            MultiEmbodimentActionEncoder
        )
    return isinstance(module, module_options)


def fsdp_ema_setup(ema_model, fsdp_config, shard_mode):
    for param in ema_model.parameters():
        param.requires_grad = False

    ema_model = fsdp_wrapper(ema_model, fsdp_config, shard_mode)
    return ema_model


@torch.no_grad()
def fsdp_ema_update(ema_model, model, decay=0.9999):
    ema_handles = traversal_utils._get_fsdp_handles(ema_model)
    new_handles = traversal_utils._get_fsdp_handles(model)
    assert len(ema_handles) == len(new_handles)
    ema_params = []
    new_params = []

    for ema_handle, new_handle in zip(ema_handles, new_handles):
        if ema_handle.flat_param is not None and new_handle.flat_param.requires_grad:
            ema_params.append(ema_handle.flat_param.data)
            new_params.append(new_handle.flat_param.data.to(dtype=ema_handle.flat_param.dtype))

    torch._foreach_mul_(ema_params, decay)
    torch._foreach_add_(ema_params, new_params, alpha=1 - decay)
