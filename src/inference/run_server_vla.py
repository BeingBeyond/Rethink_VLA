
import argparse
import torch
import numpy as np
import random
import tyro
from typing import Optional

from .internvl_policy import InternVLPolicy
from .internvl_service import InternVLInferenceServer

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    print(f"--- Random seed set to {seed} for reproducibility ---")

from dataclasses import dataclass

@dataclass
class ServerArgs:
    model_path: str

    port: int = 5555
    host: str = "0.0.0.0"
    api_token: Optional[str] = None
    seed: int = 42

    prompt_template: str = "long"
    prop_pos: str = "front"

    data_config_name: str = ""
    embodiment_tag: str = ""

    dataset_name: str = ""
    model_name: str = ""

    llm_template_name: str = "internvl2_5"

    max_view_num: int = -1
    use_fixed_view: bool = False

    # Flow Matching Parameter Override
    num_inference_timesteps: Optional[int] = None
    """Override: Number of flow matching denoising steps (default: use model config)."""

    metadata_variant: Optional[str] = None
    """Metadata variant to use: None (auto), 'merged', or specific variant name like 'adamu_pick_simple' or 'PND_AdamU'"""

    stats_selection_mode: str = "auto"
    """Stats selection mode for hierarchical metadata: 'auto' (default), 'task', 'embodiment', 'total'"""


def main(args: ServerArgs):
    
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running policy on device: {device}")

    if args.prompt_template == "short":
        instruction_template = "{task_description}"
    else:
        instruction_template = "According to the instruction '{task_description}', what's the micro-step actions in the next {k} steps?"

    print("--- 2. Initializing InternVLPolicy ---")
    policy = InternVLPolicy(
        model_path=args.model_path,
        data_config_name=args.data_config_name,
        embodiment_tag=args.embodiment_tag,
        dataset_name=args.dataset_name,
        model_name=args.model_name,
        instruction_template=instruction_template,
        llm_template_name=args.llm_template_name,
        prop_pos=args.prop_pos,
        max_view_num=args.max_view_num,
        use_fixed_view=args.use_fixed_view,
        device=device,
        # Flow matching parameter override
        num_inference_timesteps=args.num_inference_timesteps,
        # Metadata variant selection
        metadata_variant=args.metadata_variant,
        stats_selection_mode=args.stats_selection_mode,
    )
    
    print(f"--- 3. Starting Inference Server on {args.host}:{args.port} ---")
    server = InternVLInferenceServer(
        policy=policy,
        port=args.port,
        host=args.host,
        api_token=args.api_token
    )
    server.run()

if __name__ == "__main__":
    args = tyro.cli(ServerArgs)
    main(args)