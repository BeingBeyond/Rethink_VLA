# !/bin/bash

export PYTHONPATH=.
export NCCL_IB_DISABLE=0
export NO_ALBUMENTATIONS_UPDATE=1

# ============ Model and Data Paths ============
PRETRAIN_MODEL="/share/pretrained/mllm/InternVL/InternVL3_5-2B"
EXPERT_MODEL="/share/pretrained/llm/Qwen/Qwen3-0.6B"
EMBODIMENT_DATASET="M1_(oxe6)"
DATASET_CONFIG_FILE="configs/pretrain/${EMBODIMENT_DATASET}.yaml"
ACTION_REP="eef_relative"

# ============ Global Configuration ============
NUM_GPUS=8
NUM_WORKERS=12
PREFETCH_FACTOR=8
MASTER_PORT=29106

# ============ Stage Configuration ============
# Stage 1: Freeze MLLM, High LR
STAGE1_STEPS=40000
STAGE1_LR=1e-4
# Stage 2: Unfreeze (based on config), Low LR
STAGE2_STEPS=200000
STAGE2_LR=2e-5
SAVE_STEPS=10000 # Save every 10k steps

# ============ Sequence & Image Configuration ============
MAX_NUM_TOKENS=14848
EXPECTED_NUM_TOKENS=14336
PREFER_BUFFER_BEFORE=4096
MAX_BUFFER_SIZE=4
ATTN_MODE="causal"
FORCE_IMAGE_SIZE=224
MAX_VIEW_NUM=-1
USE_FIXED_VIEW=False
DOWN_SAMPLE_RATIO=0.5
ACTION_CHUNK_LENGTH=15

# ============ Freezing Configuration (Base) ============
FREEZE_MLLM=False       # Base setting (will be overridden in Stage 1)

# ============ Output Configuration ============
# Naming convention
MODEL_NAME="pretrain-${EMBODIMENT_DATASET}-${ACTION_REP}_chunk-${ACTION_CHUNK_LENGTH}_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="pretrain/${MODEL_NAME}"
LOG_BASE_DIR="pretrain"

# Stage 1 resume path calculation (assuming standard huggingface trainer saving format)
STAGE2_RESUME_CKPT="${OUTPUT_DIR}/stage1/checkpoint-${STAGE1_STEPS}" 

# Create directories
if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "${OUTPUT_DIR}"/{stage1,code}
fi

# Copy script and code
cp "$0" "${OUTPUT_DIR}/"
cp -r src "${OUTPUT_DIR}/code/"

# ============ Common Arguments ============
# Arguments shared between both stages
COMMON_ARGS=(
  --mllm_path ${PRETRAIN_MODEL}
  --expert_path ${EXPERT_MODEL}
  --layer_module Qwen3MoTDecoderLayer
  --is_relative True
  --action_representation ${ACTION_REP}
  --use_expert True
  --use_flow_matching True
  --llm_qk_norm True
  --from_scratch True
  --state_dropout_prob 0.2
  --vit_dropout_prob 0.2
  --action_chunk_length ${ACTION_CHUNK_LENGTH}
  --max_num_tokens ${MAX_NUM_TOKENS}
  --max_num_tokens_per_sample ${MAX_NUM_TOKENS}
  --expected_num_tokens ${EXPECTED_NUM_TOKENS}
  --prefer_buffer_before ${PREFER_BUFFER_BEFORE}
  --max_buffer_size ${MAX_BUFFER_SIZE}
  --attn_mode ${ATTN_MODE}
  --max_view_num ${MAX_VIEW_NUM}
  --use_fixed_view ${USE_FIXED_VIEW}
  --force_image_size ${FORCE_IMAGE_SIZE}
  --down_sample_ratio ${DOWN_SAMPLE_RATIO}
  --dataset_config_file ${DATASET_CONFIG_FILE}
  --conv_style "internvl2_5"
  --vision_select_layer -1
  --prompt_template long
  --use_fast_tokenizer True
  --remove_unused_columns False
  --num_workers ${NUM_WORKERS}
  --prefetch_factor ${PREFETCH_FACTOR}
  --logging_steps 10
  --weight_decay 1e-5
  --warmup_ratio 0.05
  --lr_scheduler cosine
  --use_ema_update False
  --max_seq_length 16384
  --grad_checkpoint False
  --gradient_accumulation_steps 1
)

echo "=========================================="
echo "Starting 2-Stage Training"
echo "Output Directory: ${OUTPUT_DIR}"
echo "=========================================="

# =============================================================================
# STAGE I (40k steps, Freeze MLLM)
# =============================================================================
echo "[INFO] Starting Stage 1..."

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=${NUM_GPUS} \
  --master_port=${MASTER_PORT} \
  src/train/pretrain_unified_navit.py \
  "${COMMON_ARGS[@]}" \
  --freeze_mllm True \
  --output_dir "${OUTPUT_DIR}/stage1" \
  --max_steps ${STAGE1_STEPS} \
  --save_steps ${STAGE1_STEPS} \
  --learning_rate ${STAGE1_LR} \
  --logging_dir "${LOG_BASE_DIR}/stage1" \
  2>&1 | tee "${OUTPUT_DIR}/stage1_training.log"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "[ERROR] Stage 1 failed. Exiting."
    exit 1
fi

echo "[INFO] Stage 1 Complete. Preparing Stage 2..."

# =============================================================================
# STAGE II (200k steps, Unfreeze based on config, Resume from Stage 1)
# =============================================================================
echo "[INFO] Starting Stage 2..."

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=${NUM_GPUS} \
  --master_port=${MASTER_PORT} \
  src/train/pretrain_unified_navit.py \
  "${COMMON_ARGS[@]}" \
  --freeze_mllm ${FREEZE_MLLM} \
  --output_dir "${OUTPUT_DIR}" \
  --logging_dir "${LOG_BASE_DIR}" \
  --max_steps ${STAGE2_STEPS} \
  --save_steps ${SAVE_STEPS} \
  --learning_rate ${STAGE2_LR} \
  --resume_from "${STAGE2_RESUME_CKPT}" \
  --resume_model_only True \
  2>&1 | tee "${OUTPUT_DIR}/stage2_training.log"

echo "=========================================="
echo "Training Complete!"
echo "Final Output: ${OUTPUT_DIR}"
echo "=========================================="