import torch.nn.functional as F
import os
import torch
import torch.utils.checkpoint
from typing import List, Optional, Tuple, Union
from torch import nn
from torch.distributions import Beta

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging
from transformers.feature_extraction_utils import BatchFeature
from src.utils.conversation import get_conv_template
from src.utils.constants import LLM_MODEL_ARCH, VIT_MODEL_ARCH, CONNECTOR_ARCH
from .vit_model.internvit_navit import has_flash_attn
from .layers import *
from torch.nn.attention.flex_attention import create_block_mask
from .model_config import BeingHConfig
from torch.nn.attention.flex_attention import or_masks, and_masks

logger = logging.get_logger(__name__)


def create_sparse_mask(document_lens, split_lens, attn_modes, device):
    def causal_mask(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def full_mask(b, h, q_idx, kv_idx):
        return (split_seq_id[q_idx] == split_seq_id[kv_idx]) & (split_seq_id[q_idx] >= 0)

    def sample_mask(b, h, q_idx, kv_idx):
        return document_id[q_idx] == document_id[kv_idx]

    split_seq_id_list = []
    for i, (length, mode) in enumerate(zip(split_lens, attn_modes)):
        value = i if mode == 'full' else -1
        split_seq_id_list.extend([value] * length)

    split_seq_id = torch.tensor(split_seq_id_list, dtype=torch.float32, device=device)

    document_id = torch.cat([
        torch.full((l,), i, dtype=torch.float32) 
        for i, l in enumerate(document_lens, start=1)
    ]).to(device)

    return and_masks(or_masks(causal_mask, full_mask), sample_mask)


class BeingH(PreTrainedModel):
    config_class = BeingHConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'beingh'
    _no_split_modules = ['InternVisionModel', 'InternLM2DecoderLayer', 'Qwen2DecoderLayer']
    
    _supports_flash_attn_2 = True
    supports_gradient_checkpointing = True

    def __init__(self, language_model, vit_model, connector, config: BeingHConfig, use_flash_attn=True):
        super().__init__(config)

        self.select_layer = config.select_layer
        self.template = config.template
        self.downsample_ratio = config.downsample_ratio

        #self.llm_arch_name = config.llm_config.architectures[0]
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vit_config.use_flash_attn = True if use_flash_attn else False
        config.llm_config.attn_implementation = 'flash_attention_2' if use_flash_attn else 'eager'

        self.config = config

        self.vit_model = vit_model
        self.language_model = language_model
        self.connector = connector
        self.use_expert = config.use_expert
        self.use_flow_matching = config.use_flow_matching

        self.hidden_size = config.llm_config.hidden_size
        self.action_hidden_size = config.llm_config.expert_config.hidden_size if \
                                self.use_expert else config.llm_config.hidden_size
        
        self.proprio_encoder = nn.Sequential(
            nn.Linear(99, self.action_hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.action_hidden_size // 2, self.action_hidden_size)
        )
        
        self.max_state_dim = config.max_state_dim
        self.max_action_dim = config.max_action_dim
        self.action_chunk_length = config.action_chunk_length
        self.gen_action_type = config.gen_action_type

        self.layer_select_for_action = config.layer_select_for_action
        self.action_token_num = config.action_token_num
        self.k_token_one_action = config.k_token_one_action
        self.learnable_action_query = config.learnable_action_query
        self.bid_attn = config.bid_attn
        self.use_features = config.use_features
        self.max_num_embodiments = config.max_num_embodiments

        self.unified_state_dim = 200
        self.unified_action_dim = 200

        # Proprioception Encoder
        self.proprio_encoder_robot = SimpleMLP(
            input_dim=self.unified_state_dim,
            hidden_dim=self.action_hidden_size,
            output_dim=self.action_hidden_size,
        )

        if self.use_flow_matching:
            logger.info("Using Flow Matching for action generation.")

            self.action_encoder = ActionEncoder(
                action_dim=self.unified_action_dim,
                hidden_size=self.action_hidden_size,
            )
            self.action_decoder = SimpleMLP(
                input_dim=self.action_hidden_size,
                hidden_dim=self.action_hidden_size,
                output_dim=self.unified_action_dim,
            )
            self.noise_beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
            self.num_timestep_buckets = config.num_timestep_buckets
            self.noise_s = config.noise_s
            self.num_inference_timesteps = config.num_inference_timesteps

            self.action_to_vlm_proj = None
            self.vlm_to_action_proj = None

        else:
            logger.info("Using special action tokens for prediction.")
            self.action_decoder = SimpleMLP(
                input_dim=self.action_hidden_size,
                hidden_dim=self.action_hidden_size,
                output_dim=self.unified_action_dim,
            )

            self.action_to_vlm_proj = None
            self.vlm_to_action_proj = None

        self.prop_context_token_id = config.prop_context_token_id
        self.action_token_ids = config.action_token_ids

        self.img_context_token_id = self.config.img_context_token_id
        self.action_token_ids = self.config.action_token_ids
        self.prop_context_token_id = self.config.prop_context_token_id
        
        # self.template = "internvl2_5"
        self.conv_template = get_conv_template(self.template)
        if hasattr(config, 'system_message'):
            self.system_message = config.system_message
        else:
            self.system_message = self.conv_template.system_message
        self.num_samples = 0
        self.optimize_rate = 0.0

        self._init_weights()

    def _init_weights(self):
        for name, k in self.named_parameters():
            if any(n in name for n in ["action_decoder", "proprio_encoder_robot", "action_encoder",
                                       "action_to_vlm_proj", "vlm_to_action_proj"]):
                if "weight" in name:
                    if len(k.shape)>1:
                        nn.init.xavier_uniform_(k)
                    else:
                        nn.init.normal_(k, mean=1.0, std=0.02)
                elif "bias" in name:
                    nn.init.zeros_(k)

    def set_optimize_motion(self, optimize_rate, mot_start_id, mot_end_id):
        self.optimize_rate = optimize_rate
        self.mot_start_id = mot_start_id
        self.mot_end_id = mot_end_id
        self.vocab_mask = torch.zeros(self.language_model.config.vocab_size, dtype=torch.bool)
        self.vocab_mask[:mot_start_id] = True
        self.vocab_mask[mot_end_id + 1:] = True

    def sample_time(self, batch_size, device, dtype):
        sample = self.noise_beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.noise_s - sample) / self.noise_s

    def forward(
        self,
        sequence_length: int,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        sample_lens: List[int],
        packed_position_ids: torch.LongTensor,
        split_lens: List[int] = None,
        attn_modes: List[str] = None,
        # for visual understanding
        ce_loss_indexes: Optional[torch.BoolTensor] = None,
        packed_label_ids: Optional[torch.LongTensor] = None,
        packed_vit_tokens: Optional[torch.Tensor] = None,
        packed_vit_token_indexes: Optional[torch.LongTensor] = None,
        vit_token_seqlens: Optional[torch.IntTensor] = None,
        # for action prediction
        padded_action: Optional[torch.Tensor] = None,   # (B * Chunk, A_Dim)
        padded_action_mask: Optional[torch.Tensor] = None,  # (B * Chunk, A_Dim)
        packed_action_indexes: Optional[torch.Tensor] = None,
        padded_state: Optional[torch.Tensor] = None,    # (B, S_Dim)
        # padded_state_masks: Optional[torch.Tensor] = None,
        packed_state_indexes: Optional[torch.Tensor] = None,
        embodiment_ids: Optional[torch.Tensor] = None,  # (B,)
        return_dict: Optional[bool] = True,
        **kwargs
    ) -> torch.Tensor:
        """
        Args:
            sequence_length: length of sequence.
            packed_text_ids: 1-D int tensor, packed text token ids.
            packed_text_indexes: 1-D int tensor, packed text token indexes in sequence.
            sample_lens: A list of N ints, length of each sample in packed_sequence.
            packed_position_ids: packed 1-D positions, an image has only one global position shared
                by all latent tokens.

            packed_vit_tokens: packed patchified image tokens for vit model.
            packed_vit_position_ids: 1-D int tensor, the position of each token for vit model.
            packed_vit_token_indexes: 1-D int tensor, packed vit token indexes in sequence.
            vit_token_seqlens: 1-D int tensor, the length of each image tokens for vit model.
            packed_label_ids: 1-D int tensor, packed label token ids.
            ce_loss_indexes: 1-D bool tensor, where to compute ce loss.

            padded_latent: padded latent from VAE encoder.
            patchified_vae_latent_shapes: A list of (h, w) tuples, patchfied latent shapes of each image.
            packed_latent_position_ids: 1-D int tensor, the position of each token for latent.
            packed_vae_token_indexes: 1-D int tensor, padded image token indexes in sequence.
            packed_timesteps: 1-D float tensor, flow timesteps. 0 indicates use clean image.
            mse_loss_indexes: 1-D bool tensor, where to compute mse loss.
        """
        # text embedding
        device = packed_text_ids.device

        packed_text_embedding = self.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = packed_text_embedding.new_zeros(size=(sequence_length, self.hidden_size))
    

        if self.use_expert:
            packed_sequence_gen = packed_text_embedding.new_zeros(size=(sequence_length, self.action_hidden_size))
        packed_sequence[packed_text_indexes] = packed_text_embedding

        # vit embeddings
        vit_embeds = self.extract_feature(packed_vit_tokens)
        vit_embeds = vit_embeds.reshape(-1, self.config.llm_config.hidden_size)#.to(dtype)
        packed_sequence[packed_vit_token_indexes] = vit_embeds

        # state and action
        packed_state_embeds = None
        prefix_mask_rtc = None  # Will be set if Training-Time RTC is enabled

        if padded_state is not None:
            packed_state_embeds = self.proprio_encoder_robot(padded_state)
            B = padded_action.shape[0] // self.action_chunk_length

            if self.use_flow_matching:
                padded_action_target = padded_action  # x1
                noise = torch.randn(padded_action_target.shape, device=device, dtype=padded_action_target.dtype)  # x0

                t = self.sample_time(B, device, padded_action_target.dtype)  # (B,)

                target_reshaped = padded_action_target.view(B, self.action_chunk_length, -1)
                noise_reshaped = noise.view(B, self.action_chunk_length, -1)
                t_reshaped = t.view(B, 1, 1)
                noisy_trajectory_3d = (1 - t_reshaped) * noise_reshaped + t_reshaped * target_reshaped
                velocity_target = padded_action_target - noise

                t_discretized = (t * self.num_timestep_buckets).long()

                action_features_3d = self.action_encoder(noisy_trajectory_3d, t_discretized)
                action_features = action_features_3d.view(B * self.action_chunk_length, -1)

        if self.use_expert and padded_state is not None:
            packed_sequence_gen[packed_state_indexes] = packed_state_embeds
            if self.use_flow_matching:
                packed_sequence_gen[packed_action_indexes] = action_features

            packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
            packed_sequence_und = packed_sequence[packed_und_token_indexes]

            packed_gen_token_indexes = torch.cat([packed_state_indexes, packed_action_indexes], dim=0)
            packed_sequence_gen = packed_sequence_gen[packed_gen_token_indexes]
        elif self.use_expert and padded_state is None:
            # only exist vlm data
            packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
            packed_sequence_und = packed_sequence[packed_und_token_indexes] # sample-order -> modality-order
            packed_gen_token_indexes = torch.tensor([], dtype=torch.long, device=device)
            packed_sequence_gen = torch.tensor([], dtype=packed_sequence_und.dtype, device=device).view(0, self.action_hidden_size)
        else:
            packed_sequence[packed_state_indexes] = packed_state_embeds

            if self.use_flow_matching:
                packed_sequence[packed_action_indexes] = action_features

            packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes, packed_state_indexes, packed_action_indexes], dim=0)
            packed_sequence_und = packed_sequence[packed_und_token_indexes] # sample-order -> modality-order
            packed_gen_token_indexes = torch.tensor([], dtype=torch.long, device=device)
            packed_sequence_gen = torch.tensor([], dtype=packed_sequence_und.dtype, device=device).view(0, self.action_hidden_size)
       
        sparse_mask = create_sparse_mask(
            document_lens=sample_lens,
            split_lens=sample_lens if self.config.attn_mode=="causal" else split_lens, 
            attn_modes=attn_modes, 
            device=device
        )

        seqlen = sum(sample_lens)

        block_mask = create_block_mask(
            sparse_mask, B=1, H=self.config.llm_config.num_attention_heads, 
            Q_LEN=seqlen, KV_LEN=seqlen, 
            device=packed_text_embedding.device, BLOCK_SIZE=128, _compile=True
        )

        attention_mask = block_mask

        extra_inputs = {
            "packed_und_token_indexes": packed_und_token_indexes,
            "packed_gen_token_indexes": packed_gen_token_indexes,
        }
      
        hidden_states_und, hidden_states_gen = self.language_model.forward_train(
            packed_sequence_und=packed_sequence_und,
            packed_sequence_gen=packed_sequence_gen,
            sample_lens=split_lens,
            attention_mask=attention_mask,
            packed_position_ids=packed_position_ids,
            **extra_inputs,
        )
        
        und_loss = torch.tensor(0.0, device=device)
        if ce_loss_indexes is not None:
            packed_sequence[packed_und_token_indexes] = hidden_states_und
            packed_ce_preds = self.language_model.lm_head(packed_sequence[ce_loss_indexes])
            und_loss = F.cross_entropy(packed_ce_preds, packed_label_ids)

        # calculate action loss
        action_loss = torch.tensor(0.0, device=device)
        if padded_action is not None and len(self.action_token_ids) > 0:
            if self.use_expert:
                start_index_for_action = len(packed_state_indexes)
                last_hidden_state_act = hidden_states_gen[start_index_for_action:]
            else:
                start_index_for_action = (
                    len(packed_text_indexes) + 
                    len(packed_vit_token_indexes) + 
                    len(packed_state_indexes)
                )
                last_hidden_state_act = hidden_states_und[start_index_for_action:]

            if last_hidden_state_act.shape[0] > 0:
                assert last_hidden_state_act.shape[0] == len(packed_action_indexes)

                if self.use_flow_matching:
                    # Decode action velocity using 3D format (B, chunk_length, hidden_dim)
                    predicted_velocity = self.action_decoder(
                        last_hidden_state_act.reshape(B, self.action_chunk_length, -1)
                    )
                    masked_mse_loss = F.mse_loss(
                        predicted_velocity.view(B * self.action_chunk_length, -1),
                        velocity_target,
                        reduction="none"
                    ) * padded_action_mask.float()

                    action_loss = masked_mse_loss.sum() / (padded_action_mask.sum() + 1e-8)
                else:
                    predicted_actions = self.action_decoder(
                        last_hidden_state_act.reshape(B, self.action_chunk_length, -1)
                    )
                    action_loss = F.l1_loss(predicted_actions.view(B * self.action_chunk_length, -1), padded_action, reduction="none") * padded_action_mask.float()
                    action_loss = action_loss.sum() / (padded_action_mask.sum() + 1e-8)
       
        return dict(action_loss=action_loss, und_loss=und_loss)

    @torch.no_grad()
    def get_action_bagel(
        self,
        sequence_length: int,
        packed_text_ids: torch.LongTensor,
        packed_text_indexes: torch.LongTensor,
        sample_lens: Union[List[int], torch.Tensor],
        packed_position_ids: torch.LongTensor,
        split_lens: List[int],
        attn_modes: List[str],
        packed_vit_tokens: Optional[torch.Tensor] = None,
        packed_vit_token_indexes: Optional[torch.LongTensor] = None,
        packed_action_indexes: Optional[torch.Tensor] = None,
        padded_state: Optional[torch.Tensor] = None,
        packed_state_indexes: Optional[torch.Tensor] = None,
        embodiment_ids: Optional[torch.Tensor] = None,  # (B,)
        **kwargs
    ):
        self.eval()
        device = packed_text_ids.device

        packed_text_embedding = self.language_model.get_input_embeddings()(packed_text_ids)
        packed_sequence = torch.zeros(size=(sequence_length, self.hidden_size), device=device, dtype=packed_text_embedding.dtype)
        
        packed_sequence[packed_text_indexes] = packed_text_embedding
        vit_embeds = self.extract_feature(packed_vit_tokens)
        vit_embeds = vit_embeds.reshape(-1, self.config.llm_config.hidden_size)
        packed_sequence[packed_vit_token_indexes] = vit_embeds.to(packed_sequence.dtype)

        if padded_state is not None:
            packed_state_embeds = self.proprio_encoder_robot(padded_state.to(packed_sequence.dtype))

            if self.use_expert:
                packed_sequence_gen = torch.zeros(size=(sequence_length, self.action_hidden_size), device=device, dtype=packed_text_embedding.dtype)
                packed_sequence_gen[packed_state_indexes] = packed_state_embeds
            else:
                packed_sequence[packed_state_indexes] = packed_state_embeds

        sample_lens_list = sample_lens if isinstance(sample_lens, list) else sample_lens.tolist()
        seqlen = sum(sample_lens_list)
        B = 1

        BLOCK_SIZE = 128
        padding_len = (BLOCK_SIZE - (seqlen % BLOCK_SIZE)) % BLOCK_SIZE

        if padding_len > 0:
            # Add a dummy sample for padding
            padded_sample_lens_list = sample_lens_list + [padding_len]
            # Assume causal attention for the padded part
            padded_attn_modes = attn_modes + ['causal']
            padded_seqlen = seqlen + padding_len
        else:
            padded_sample_lens_list = sample_lens_list
            padded_attn_modes = attn_modes
            padded_seqlen = seqlen

        sparse_mask = create_sparse_mask(
            document_lens=padded_sample_lens_list,
            split_lens=padded_sample_lens_list,
            attn_modes=padded_attn_modes,
            device=device
        )

        block_mask = create_block_mask(
            sparse_mask, B=1, H=self.config.llm_config.num_attention_heads,
            Q_LEN=padded_seqlen, KV_LEN=padded_seqlen,
            device=device, BLOCK_SIZE=BLOCK_SIZE, _compile=True
        )
        attention_mask_for_llm = block_mask

        if self.use_flow_matching:
            num_steps = self.num_inference_timesteps
            dt = 1.0 / num_steps
            action_shape = (B, self.action_chunk_length, self.unified_action_dim)
            actions = torch.randn(action_shape, device=device, dtype=packed_text_embedding.dtype)

            base_packed_sequence = packed_sequence.clone()
            if self.use_expert:
                base_packed_sequence_gen = packed_sequence_gen.clone()

            # Total iterations: 1 baseline
            total_iterations = 1
            predicted_action_emb = None

            for iteration in range(total_iterations):
                # Reset actions for each iteration (start from noise)
                actions = torch.randn(action_shape, device=device, dtype=packed_text_embedding.dtype)

                for t_step in range(num_steps):
                    t_continuous = t_step / float(num_steps)
                    t_discretized = int(t_continuous * self.num_timestep_buckets)
                    timesteps_tensor = torch.full(size=(B,), fill_value=t_discretized, device=device)

                    action_features = self.action_encoder(actions, timesteps_tensor)
                    action_features_flat = action_features.reshape(B * self.action_chunk_length, -1)

                    current_packed_sequence = base_packed_sequence.clone()
                    if self.use_expert:
                        current_packed_sequence_gen = base_packed_sequence_gen.clone()
                        current_packed_sequence_gen[packed_action_indexes] = action_features_flat.to(current_packed_sequence_gen.dtype)
                    else:
                        current_packed_sequence[packed_action_indexes] = action_features_flat.to(current_packed_sequence.dtype)

                    # Prepare token indexes for LLM
                    if self.use_expert:
                        packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
                        packed_gen_token_indexes = torch.cat([packed_state_indexes, packed_action_indexes], dim=0)
                        current_packed_sequence_und = current_packed_sequence[packed_und_token_indexes]
                        current_packed_sequence_gen_slice = current_packed_sequence_gen[packed_gen_token_indexes]
                    else:
                        packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes, packed_state_indexes, packed_action_indexes], dim=0)
                        packed_gen_token_indexes = torch.tensor([], dtype=torch.long, device=device)
                        current_packed_sequence_und = current_packed_sequence[packed_und_token_indexes]
                        current_packed_sequence_gen_slice = torch.tensor([], dtype=packed_text_embedding.dtype, device=device).view(0, self.action_hidden_size)

                    extra_inputs = {
                        "packed_und_token_indexes": packed_und_token_indexes,
                        "packed_gen_token_indexes": packed_gen_token_indexes
                    }
                    hidden_states_und, hidden_states_gen = self.language_model.forward_train(
                        packed_sequence_und=current_packed_sequence_und, packed_sequence_gen=current_packed_sequence_gen_slice,
                        sample_lens=sample_lens_list, attention_mask=attention_mask_for_llm,
                        packed_position_ids=packed_position_ids, **extra_inputs,
                    )

                    if self.use_expert:
                        last_hidden_state_act = hidden_states_gen[len(packed_state_indexes):]
                    else:
                        start_idx = len(packed_text_indexes) + len(packed_vit_token_indexes) + len(packed_state_indexes)
                        last_hidden_state_act = hidden_states_und[start_idx:]

                    pred_velocity = self.action_decoder(
                        last_hidden_state_act.reshape(B, self.action_chunk_length, -1)
                    )

                    actions = actions + dt * pred_velocity

            predicted_actions = actions
            predicted_actions = predicted_actions.reshape(B * self.action_chunk_length, -1)
            
        else:
            if self.use_expert:

                packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)
                packed_sequence_und = packed_sequence[packed_und_token_indexes]

                packed_gen_token_indexes = torch.cat([packed_state_indexes, packed_action_indexes], dim=0)
                packed_sequence_gen = packed_sequence_gen[packed_gen_token_indexes]
            else:

                packed_und_token_indexes = torch.cat([
                    packed_text_indexes, packed_vit_token_indexes, packed_state_indexes, packed_action_indexes
                ], dim=0)
                packed_sequence_und = packed_sequence[packed_und_token_indexes]
                packed_gen_token_indexes = torch.tensor([], dtype=torch.long, device=device)
                packed_sequence_gen = torch.tensor([], dtype=packed_sequence_und.dtype, device=device).view(0, self.action_hidden_size)

            extra_inputs = {
                "packed_und_token_indexes": packed_und_token_indexes,
                "packed_gen_token_indexes": packed_gen_token_indexes,
            }

            hidden_states_und, hidden_states_gen = self.language_model.forward_train(
                packed_sequence_und=packed_sequence_und,
                packed_sequence_gen=packed_sequence_gen,
                sample_lens=sample_lens_list,
                attention_mask=attention_mask_for_llm,
                packed_position_ids=packed_position_ids,
                **extra_inputs,
            )

            if self.use_expert:
                start_index_for_action = len(packed_state_indexes) if packed_state_indexes is not None else 0
                last_hidden_state_act = hidden_states_gen[start_index_for_action:]
            else:
                len_text = len(packed_text_indexes)
                len_vit = len(packed_vit_token_indexes)
                len_state = len(packed_state_indexes)
                start_index_for_action = len_text + len_vit + len_state
                last_hidden_state_act = hidden_states_und[start_index_for_action:]

            predicted_actions = self.action_decoder(
                    last_hidden_state_act.reshape(B, self.action_chunk_length, -1)
                )
            predicted_actions = predicted_actions.reshape(B * self.action_chunk_length, -1)

        return {"action_pred": predicted_actions}

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vit_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vit_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.connector(vit_embeds)
        return vit_embeds

    @property
    def lm_head(self):
        # for models like InternVL, lm_head is a function of language_model
        return self.language_model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """Load a pretrained BeingVLA model with comprehensive checkpoint support.

        This method handles:
        1. Sharded safetensors checkpoints (model-00001-of-00004.safetensors)
        2. Single safetensors files (model.safetensors)  
        3. PyTorch checkpoints (pytorch_model.bin, pytorch_model.pt)
        4. Original InternVL models with automatic format conversion
        """

        config = kwargs.pop('config', None)
        if config is None:
            # Load config manually to ensure compatibility
            config = cls.config_class.from_pretrained(
                pretrained_model_name_or_path,
                **kwargs
            )
     
        CustomForCausalLM  = LLM_MODEL_ARCH[config.llm_config.architectures[0]][1]
        language_model = CustomForCausalLM(config.llm_config)

        CustomViTConfig, CustomViTModel = VIT_MODEL_ARCH[config.vit_config.architectures[0]]
        #config.vit_config = CustomViTConfig(**config.vit_config)
        vit_model = CustomViTModel(config.vit_config)
        config.connector_arch = "internvl_connector"
        connector = CONNECTOR_ARCH[config.connector_arch](
            llm_hidden_size=config.llm_config.hidden_size,
            vit_hidden_size=config.vit_config.hidden_size,
            downsample_ratio=config.downsample_ratio,
        )

        # Create the model instance with our custom init parameters
        model = cls(language_model, vit_model, connector, config)

        state_dict = None
        if os.path.isdir(pretrained_model_name_or_path):
            index_file = os.path.join(pretrained_model_name_or_path, "model.safetensors.index.json")
            if os.path.exists(index_file):
                # Load sharded safetensors model
                from safetensors.torch import load_file
                import json
                
                print(f"Loading sharded model from {pretrained_model_name_or_path}")
                with open(index_file, 'r') as f:
                    index = json.load(f)
                
                # Load all unique shard files
                shard_files = set(index['weight_map'].values())
                state_dict = {}
                
                for shard_file in sorted(shard_files):
                    shard_path = os.path.join(pretrained_model_name_or_path, shard_file)
                    print(f"Loading shard: {shard_file}")
                    shard_dict = load_file(shard_path)
                    state_dict.update(shard_dict)
            else:
                # Check for single checkpoint files
                for filename in ['pytorch_model.bin', 'model.safetensors', 'pytorch_model.pt']:
                    candidate = os.path.join(pretrained_model_name_or_path, filename)
                    if os.path.exists(candidate):
                        # Load state dict based on file format
                        if candidate.endswith('.safetensors'):
                            from safetensors.torch import load_file
                            state_dict = load_file(candidate)
                        else:
                            state_dict = torch.load(candidate, map_location='cpu', weights_only=False)
                        break

        if state_dict is not None:
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded BeingH model from {pretrained_model_name_or_path}")
        else:
            print(f"No checkpoint found at {pretrained_model_name_or_path}, model initialized from config only")

        # Handle dtype conversion if specified
        torch_dtype = kwargs.get('torch_dtype', None)
        if torch_dtype is not None:
            model = model.to(torch_dtype)
        
        return model
