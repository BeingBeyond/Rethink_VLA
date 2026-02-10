import os
import glob
import torch
import logging
from safetensors import safe_open
from transformers import PretrainedConfig
from src.utils.constants import (BOX_END_TOKEN, BOX_START_TOKEN, IMG_CONTEXT_TOKEN,  
                                 QUAD_END_TOKEN, QUAD_START_TOKEN, REF_END_TOKEN, REF_START_TOKEN)
from src.utils.constants import LLM_MODEL_ARCH, VIT_MODEL_ARCH, CONNECTOR_ARCH, MAP_MLLM_LM


def check_embedding_freeze_status(model):
    if not hasattr(model, 'language_model'):
        print("No 'language_model'")
        return
        
    print("\n--- Check Embedding Freeze Status ---")
    
    try:
        input_embeddings = model.language_model.get_input_embeddings()
        is_frozen = not input_embeddings.weight.requires_grad
        status = "🥶 Frozen" if is_frozen else "🔥 Trainable"
        print(f"Input Token Embeddings: {status}")
    except AttributeError:
        print("Cannot access Input Token Embeddings.")

    try:
        output_embeddings = model.language_model.get_output_embeddings()
        is_frozen = not output_embeddings.weight.requires_grad
        status = "🥶 Frozen" if is_frozen else "🔥 Trainable"
        print(f"Output LM Head:         {status}")
    except AttributeError:
        print("Cannot access Output LM Head.")

    try:
        input_embeddings = model.language_model.get_input_embeddings()
        output_embeddings = model.language_model.get_output_embeddings()
        if input_embeddings.weight is output_embeddings.weight:
            print("Weight Tying Status: ✅ Tied (Input and Output share the same weights)")
        else:
            print("Weight Tying Status: ❌ Not Tied (Input and Output are independent weights)")
    except AttributeError:
        print("Cannot determine weight tying status.")
        
    print("---------------------------------\n")

def check_selective_embedding_freeze(model, num_old_tokens):
    if not hasattr(model, 'language_model'):
        print("Model does not have 'language_model' attribute.")
        return
        
    print("\n--- Detailed Check for Selective Embedding Freezing ---")
    
    try:
        input_embeddings = model.language_model.get_input_embeddings()
        weight = input_embeddings.weight
        
        last_old_token_idx = num_old_tokens - 1
        old_token_grad_status = weight.requires_grad if last_old_token_idx < 0 else weight[last_old_token_idx].requires_grad
        old_slice_requires_grad = weight[:num_old_tokens].requires_grad

        status_old = "🔥 Trainable" if old_slice_requires_grad else "🥶 Frozen"
        print(f"Original Token Embeddings (index 0 to {last_old_token_idx}): {status_old}")
        if old_slice_requires_grad:
            print("  [Warning] Original Token Embeddings are trainable. This might not be expected!")

        first_new_token_idx = num_old_tokens
        if first_new_token_idx < len(weight):
            new_slice_requires_grad = weight[first_new_token_idx:].requires_grad
            status_new = "🔥 Trainable" if new_slice_requires_grad else "🥶 Frozen"
            print(f"New Token Embeddings (index {first_new_token_idx} onwards): {status_new}")
            if not new_slice_requires_grad:
                print("  [Warning] New Token Embeddings are frozen. This might not be expected!")
        else:
            print("No new tokens found in the vocabulary.")

    except Exception as e:
        print(f"Error occurred during check: {e}")
        
    print("-----------------------------------------\n")

    
def verify_hook_registration(model, param_name="language_model.model.embed_tokens.weight"):
    print(f"\n--- Verify Hook Registration Status ({param_name}) ---")
    
    target_param = None
    for name, param in model.named_parameters():
        if name == param_name:
            target_param = param
            break
            
    if target_param is None:
        print(f"[Error] Parameter named '{param_name}' not found.")
        print("--------------------------------------------------\n")
        return

    if target_param.requires_grad:
        print("Parameter requires_grad: ✅ True (Required for Hook method)")
    else:
        print("Parameter requires_grad: ❌ False [Warning] Hook method requires this to be True!")

    if hasattr(target_param, '_backward_hooks') and target_param._backward_hooks:
        num_hooks = len(target_param._backward_hooks)
        print(f"Hook Registration: ✅ Success (Detected {num_hooks} backward hooks)")
    else:
        print("Hook Registration: ❌ Failed (No backward hooks detected)")
        
    print("--------------------------------------------------\n")


def add_special_tokens(tokenizer, model_args):
    if tokenizer.pad_token is None:  # <unk>
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        
    all_special_tokens = []
    for k, v in tokenizer.special_tokens_map.items():
        if isinstance(v, str):
            all_special_tokens.append(v)
        elif isinstance(v, list):
            all_special_tokens += v
    
    new_tokens = []

    if '<|im_start|>' not in all_special_tokens:
        new_tokens.append('<|im_start|>')

    if '<|im_end|>' not in all_special_tokens:
        new_tokens.append('<|im_end|>')

    if '<vision_start>' not in all_special_tokens:
        new_tokens.append('<vision_start>')

    if '<vision_end>' not in all_special_tokens:
        new_tokens.append('<vision_end>')

    if '<|action_start|>' not in all_special_tokens:
        new_tokens.append('<|action_start|>')
        
    if '<|action_end|>' not in all_special_tokens:
        new_tokens.append('<|action_end|>')
    
    if '<|state_start|>' not in all_special_tokens:
        new_tokens.append('<|state_start|>')
        
    if '<|state_end|>' not in all_special_tokens:
        new_tokens.append('<|state_end|>')
    
    new_tokens.extend([IMG_CONTEXT_TOKEN, QUAD_START_TOKEN, QUAD_END_TOKEN, 
                       REF_START_TOKEN, REF_END_TOKEN, BOX_START_TOKEN, BOX_END_TOKEN])
                  
    proprio_context_token = '<PROP_CONTEXT>'
    action_tokens = [f'<ACTION_TOKEN_{i}>' for i in range(model_args.action_token_num)]
    
    new_tokens.append(proprio_context_token)
    new_tokens.extend(action_tokens)

    num_new_tokens = tokenizer.add_tokens(new_tokens)

    bos_token_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
    eos_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    start_of_image = tokenizer.convert_tokens_to_ids('<img>')
    end_of_image = tokenizer.convert_tokens_to_ids('</img>')
    start_of_action = tokenizer.convert_tokens_to_ids('<|action_start|>')
    end_of_action = tokenizer.convert_tokens_to_ids('<|action_end|>')
    start_of_state = tokenizer.convert_tokens_to_ids('<|state_start|>')
    end_of_state = tokenizer.convert_tokens_to_ids('<|state_end|>')

    newline_token_id = tokenizer.encode('\n')[0]
    assert len(tokenizer.encode('\n'))==1
    
    img_cxt_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    prop_context_token_id = tokenizer.convert_tokens_to_ids(proprio_context_token)
    action_token_ids = tokenizer.convert_tokens_to_ids(action_tokens)

    new_token_ids = dict(
        bos_token_id=bos_token_id, 
        eos_token_id=eos_token_id, 
        start_of_image=start_of_image, 
        end_of_image=end_of_image, 
        start_of_action=start_of_action,
        end_of_action=end_of_action,
        start_of_state=start_of_state,
        end_of_state=end_of_state,
        img_context_token_id=img_cxt_id,
        prop_context_token_id=prop_context_token_id,
        action_token_ids=action_token_ids,
        newline_token_id=newline_token_id
    )

    return tokenizer, new_token_ids, num_new_tokens, action_tokens



def parse_moe_layer_ids(moe_layer_ids, num_hidden_layers):
    if not moe_layer_ids or moe_layer_ids.strip() == "":
        return []
    
    result = []
    parts = moe_layer_ids.split(',')
    
    for part in parts:
        part = part.strip()
        if '-' in part:
            start, end = part.split('-')
            result.extend(range(int(start), int(end)))
        else:
            result.append(int(part))
    moe_layer_ids = sorted(set([num_hidden_layers-i for i in result]))
    assert all(x>=0 for x in moe_layer_ids)
    return moe_layer_ids


def load_safetensors(path):
        safetensor_files = glob.glob(f"{path}/*.safetensors")
        state_dict = {}
        for file_path in safetensor_files:
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
        return state_dict
    
    
def loading_ckpt_from_pretrained(model_args, logger):
    if model_args.mllm_path:
        mllm_config = PretrainedConfig.from_json_file(os.path.join(model_args.mllm_path, "config.json"))
        mllm_state_dict = load_safetensors(model_args.mllm_path)
        mllm_layer_names = [k.replace("vision_model", "vit_model") for k in mllm_state_dict.keys()]
        llm_config, vision_config = mllm_config.llm_config, mllm_config.vision_config

    if model_args.use_expert:
        moe_layer_ids = parse_moe_layer_ids(model_args.moe_layer_ids, llm_config['num_hidden_layers'])
        
        if len(moe_layer_ids)>0:
            llm_config['architectures'][0] += "_MoE"

    CustomConfig, CustomForCausalLM, Tokenizer = LLM_MODEL_ARCH[llm_config['architectures'][0]]

    CustomViTConfig, CustomViTModel= VIT_MODEL_ARCH[vision_config['architectures'][0]]
    CustomConnector = CONNECTOR_ARCH[model_args.connector_arch]
    
    if isinstance(llm_config, dict):
        llm_config = CustomConfig.from_dict(llm_config)
    
    llm_config._attn_implementation = 'flash_attention_2'
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.use_mot = model_args.use_expert

    if model_args.use_expert:
        expert_config = CustomConfig.from_pretrained(model_args.expert_path)   
        llm_config.expert_config = expert_config
        # this to be modified if we use different layers for und and expert
        assert llm_config.expert_config.num_hidden_layers==llm_config.num_hidden_layers
        llm_config.expert_config.moe_layer_ids = moe_layer_ids
        llm_config.expert_config.num_experts = model_args.num_experts
        llm_config.expert_config.num_experts_per_tok = model_args.num_experts_per_tok
    if model_args.mllm_path:
        language_model = CustomForCausalLM(config=llm_config)
        mllm_state_dict = language_model.custom_init_pretrained(mllm_state_dict, logger)
        vit_config = CustomViTConfig.from_dict(vision_config)
        vit_config.select_layer = mllm_config.select_layer
        vit_config.downsample_ratio = mllm_config.downsample_ratio

        vit_model = CustomViTModel(vit_config)
        mllm_state_dict = vit_model.custom_init_pretrained(mllm_state_dict, logger)

        connector = CustomConnector(
                llm_hidden_size=llm_config.hidden_size,
                vit_hidden_size=vit_config.hidden_size,
                downsample_ratio=mllm_config.downsample_ratio,
                )
        mllm_state_dict = connector.init_weights(mllm_state_dict, logger)
        assert len(mllm_state_dict)==0
    else:
        language_model = CustomForCausalLM.from_pretrained(
            model_args.llm_path, 
            config=llm_config,
            )
        vit_config = CustomViTConfig.from_pretrained(model_args.vit_path)
        if isinstance(CustomViTConfig, SiglipVisionConfig):
            vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
            vit_config.rope = model_args.vit_rope
            vit_config.use_patchify = True
            vit_config.downsample_ratio = 1
            connector = None
    
    # initialize action expert
    if hasattr(llm_config, 'expert_config') and \
        MAP_MLLM_LM[model_args.mllm_path.split("/")[-1]] == model_args.expert_path.split("/")[-1]:
        logger.info("Initialize the expert by directly copy params from the und module")
        language_model.init_mot()
    elif hasattr(llm_config, 'expert_config'):
        logger.info("Initialize the expert manually due to model size mismatch")
        # init the action expert using another model
        language_model.init_expert(model_args.expert_path, model_args.from_scratch)

    return language_model, vit_model, connector, llm_config, vit_config, Tokenizer, mllm_layer_names


def create_logger(logging_dir, rank, filename="log"):
    """
    Create a logger that writes to a log file and stdout.
    """
    if rank == 0 and logging_dir is not None:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(), 
                logging.FileHandler(f"{logging_dir}/{filename}.txt")
            ]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def get_latest_ckpt(checkpoint_dir):
    step_dirs = [d for d in os.listdir(checkpoint_dir) if os.path.isdir(os.path.join(checkpoint_dir, d))]
    if len(step_dirs) == 0:
        return None
    step_dirs = sorted(step_dirs, key=lambda x: int(x))
    latest_step_dir = os.path.join(checkpoint_dir, step_dirs[-1])
    return latest_step_dir