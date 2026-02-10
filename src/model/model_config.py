from transformers.utils import logging
from transformers.configuration_utils import PretrainedConfig
from src.utils.constants import VIT_MODEL_ARCH, LLM_MODEL_ARCH

logger = logging.get_logger(__name__)


class BeingHConfig(PretrainedConfig):
    model_type = 'beingh'
    is_composition = True

    def __init__(
            self,
            llm_config=None,
            vit_config=None,
            connector_arch=None,
            # internvl
            select_layer=-1,
            force_image_size=None,
            downsample_ratio=0.5,
            template=None,
            # action
            max_state_dim = 64,
            max_action_dim = 32,
            action_chunk_length = 16,
            loss_func = "l1",
            gen_action_type = "action_token",

            layer_select_for_action = -1,
            action_token_num = 16,
            k_token_one_action = 1,
            learnable_action_query = False,
            bid_attn = False,
            use_features = "raw_features",
            
            action_head_cfg = None,
            use_vlln = True,
            num_inference_timesteps = 4,
            prompt_template = "long",

            prop_context_token_id = None,
            action_token_ids = [],

            use_expert=True,
            use_flow_matching=False,

            attn_mode="causal",

            **kwargs):
        super().__init__(**kwargs)

        if not isinstance(llm_config, dict):
            self.llm_config = llm_config
        else:
            CustomConfig = LLM_MODEL_ARCH[llm_config['architectures'][0]][0]
            self.llm_config = CustomConfig(**llm_config)

        if not isinstance(vit_config, dict):
            self.vit_config = vit_config
        else:
            CustomViTConfig = VIT_MODEL_ARCH[vit_config['architectures'][0]][0]
            self.vit_config = CustomViTConfig(**vit_config)
        
        self.connector_arch = connector_arch

        self.template = template
        self.select_layer = select_layer
        self.force_image_size = force_image_size
        self.downsample_ratio = downsample_ratio

        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.action_chunk_length = action_chunk_length
        self.loss_func = loss_func
        self.gen_action_type = gen_action_type

        self.layer_select_for_action = layer_select_for_action
        self.action_token_num = action_token_num
        self.k_token_one_action = k_token_one_action
        self.learnable_action_query = learnable_action_query
        self.bid_attn = bid_attn
        self.use_features = use_features
        self.prompt_template = prompt_template

        self.use_expert = use_expert
        self.use_flow_matching = use_flow_matching

        self.attn_mode = attn_mode

        self.prop_context_token_id = prop_context_token_id
        self.action_token_ids = action_token_ids

        self.max_num_embodiments = 32
        self.noise_beta_alpha = 1.5
        self.noise_beta_beta = 1.0
        self.num_timestep_buckets = 1000
        self.noise_s = 0.999
        self.num_inference_timesteps = num_inference_timesteps

        if action_head_cfg is None and self.llm_config:
            print("`action_head_cfg` was not provided. Initializing with GR00T-like default values.")
            self.action_head_cfg = {
                "action_dim": self.max_action_dim,
                "action_horizon": self.action_chunk_length,
                "add_pos_embed": True,
                "backbone_embedding_dim": self.llm_config.hidden_size, 
                "diffusion_model_cfg": {
                    "attention_head_dim": 48,
                    "cross_attention_dim": self.llm_config.hidden_size,
                    "dropout": 0.2,
                    "final_dropout": True,
                    "interleave_self_attention": True,
                    "norm_type": "ada_norm",
                    "num_attention_heads": 32,
                    "num_layers": 16,
                    "output_dim": 1024
                },
                "hidden_size": 1024,
                "input_embedding_dim": 1536,
                "max_state_dim": 64,  # e.g., GR00TTransform.max_state_dim
                "max_action_dim": 32, # e.g., GR00TTransform.max_action_dim
                "model_dtype": "float32",
                "noise_beta_alpha": 1.5,
                "noise_beta_beta": 1.0,
                "noise_s": 0.999,
                "num_inference_timesteps": num_inference_timesteps,
                "num_target_vision_tokens": 32,
                "num_timestep_buckets": 1000,
                "max_num_embodiments": 1, 
                "use_vlln": use_vlln,
                "vl_self_attention_cfg": {
                    "attention_head_dim": 64,
                    "dropout": 0.2,
                    "final_dropout": True,
                    "num_attention_heads": self.llm_config.hidden_size // 64,
                    "num_layers": 4
                }
            }
        else:
            self.action_head_cfg = action_head_cfg

        if self.action_head_cfg:
            self.action_head_cfg['action_dim'] = self.max_action_dim
            self.action_head_cfg['action_horizon'] = self.action_chunk_length
            self.action_head_cfg['backbone_embedding_dim'] = self.llm_config.hidden_size
            self.action_head_cfg['diffusion_model_cfg']['cross_attention_dim'] = self.llm_config.hidden_size
