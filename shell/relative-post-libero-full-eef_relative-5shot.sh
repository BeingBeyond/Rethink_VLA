# !/bin/bash

export PYTHONPATH=.
export NCCL_IB_DISABLE=0
export NO_ALBUMENTATIONS_UPDATE=1

# ============ Model and Data Paths ============
PRETRAIN_MODEL="/share/pretrained/mllm/InternVL/InternVL3_5-2B"
EXPERT_MODEL="/share/pretrained/llm/Qwen/Qwen3-0.6B"
RESUME_MODEL="pretrain-RealSimEEFJoint-eef-relative"
RESUME_PATH="pretrain/${RESUME_MODEL}"
EMBODIMENT="libero"
EMBODIMENT_DATASET="libero_all_2view_abs_5shot"
# EMBODIMENT_DATASET="libero_all_2view_abs"
DATASET_CONFIG_FILE="configs/posttrain/${EMBODIMENT}/${EMBODIMENT_DATASET}.yaml"
ACTION_REP="eef_relative"

# ============ Training Configuration ============
NUM_GPUS=4
MAX_STEPS=30000
SAVE_STEPS=10000
LEARNING_RATE=1e-4
WEIGHT_DECAY=1e-5
WARMUP_RATIO=0.05

# ============ Data Loading ============
NUM_WORKERS=12
PREFETCH_FACTOR=8

# ============ Sequence Configuration ============
MAX_NUM_TOKENS=8192
EXPECTED_NUM_TOKENS=7680
PREFER_BUFFER_BEFORE=4096
MAX_BUFFER_SIZE=4
ATTN_MODE="causal"

# ============ Image Configuration ============
FORCE_IMAGE_SIZE=224
MAX_VIEW_NUM=-1
USE_FIXED_VIEW=False
DOWN_SAMPLE_RATIO=0.5

# ============ Action Configuration ============
ACTION_CHUNK_LENGTH=15

# ============ Freezing Configuration ============
FREEZE_MLLM=False       # Freeze MLLM for post-train
FREEZE_VIT_MLP=False   # Train ViT MLP

# ============ Output Configuration ============
MODEL_NAME="relative-${ACTION_REP}-post-${EMBODIMENT_DATASET}_${RESUME_MODEL}_freeze_mllm-${FREEZE_MLLM}_chunk-${ACTION_CHUNK_LENGTH}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="post/${MODEL_NAME}"
LOG_DIR="post"
LOG_FILE="${OUTPUT_DIR}/training.log"  # Store log in output directory

# Create output directory
if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

# Copy script and code for reproducibility
cp "$0" "${OUTPUT_DIR}/"
mkdir -p "${OUTPUT_DIR}/code"
cp -r src "${OUTPUT_DIR}/code/"

# =============================================================================
# Launch Training
# =============================================================================
torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=${NUM_GPUS} \
  --master_port=29106 \
  src/train/pretrain_unified_navit.py \
  --mllm_path ${PRETRAIN_MODEL} \
  --expert_path ${EXPERT_MODEL} \
  --resume_from ${RESUME_PATH} \
  --resume_model_only True \
  --layer_module Qwen3MoTDecoderLayer \
  --use_expert True \
  --use_flow_matching True \
  --llm_qk_norm True \
  --from_scratch True \
  --is_relative True \
  --action_representation ${ACTION_REP} \
  --freeze_mllm ${FREEZE_MLLM} \
  --freeze_vit_mlp ${FREEZE_VIT_MLP} \
  --action_chunk_length ${ACTION_CHUNK_LENGTH} \
  --max_num_tokens ${MAX_NUM_TOKENS} \
  --max_num_tokens_per_sample ${MAX_NUM_TOKENS} \
  --expected_num_tokens ${EXPECTED_NUM_TOKENS} \
  --prefer_buffer_before ${PREFER_BUFFER_BEFORE} \
  --max_buffer_size ${MAX_BUFFER_SIZE} \
  --attn_mode ${ATTN_MODE} \
  --max_view_num ${MAX_VIEW_NUM} \
  --use_fixed_view ${USE_FIXED_VIEW} \
  --force_image_size ${FORCE_IMAGE_SIZE} \
  --down_sample_ratio ${DOWN_SAMPLE_RATIO} \
  --dataset_config_file ${DATASET_CONFIG_FILE} \
  --conv_style "internvl2_5" \
  --vision_select_layer -1 \
  --prompt_template long \
  --use_fast_tokenizer True \
  --remove_unused_columns False \
  --output_dir ${OUTPUT_DIR} \
  --logging_dir ${LOG_DIR} \
  --num_workers ${NUM_WORKERS} \
  --prefetch_factor ${PREFETCH_FACTOR} \
  --max_steps ${MAX_STEPS} \
  --save_steps ${SAVE_STEPS} \
  --logging_steps 10 \
  --learning_rate ${LEARNING_RATE} \
  --weight_decay ${WEIGHT_DECAY} \
  --warmup_ratio ${WARMUP_RATIO} \
  --lr_scheduler cosine \
  --use_ema_update False \
  --max_seq_length 16384 \
  --grad_checkpoint False \
  --gradient_accumulation_steps 1 \
  2>&1 | tee "${LOG_FILE}"

echo "=========================================="
echo "Training Complete!"
echo "Output: ${OUTPUT_DIR}"
echo "Log: ${LOG_FILE}"
echo "=========================================="
