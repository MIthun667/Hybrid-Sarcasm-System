#!/usr/bin/env bash
set -Eeuo pipefail

# -----------------------------
# Path setup
# -----------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATA_DIR="$PROJECT_ROOT/processed"
SPLIT_DIR="$PROJECT_ROOT/splits"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/results}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs}"
REPORT_DIR="${REPORT_DIR:-$PROJECT_ROOT/reports}"
GEN_CONFIG_DIR="$OUTPUT_DIR/generated_configs"

SEEDS="${SEEDS:-42 43 44 45 46}"
LANGUAGES="${LANGUAGES:-en ar multi}"
PRIMARY_SEED="$(printf '%s\n' $SEEDS | head -n 1)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

RUN_DATA_PREP="${RUN_DATA_PREP:-1}"
RUN_TEACHERS="${RUN_TEACHERS:-1}"
RUN_ROUTER="${RUN_ROUTER:-1}"
RUN_BASELINES="${RUN_BASELINES:-1}"
RUN_HYBRID="${RUN_HYBRID:-1}"
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"
RUN_EVAL="${RUN_EVAL:-1}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$REPORT_DIR" "$GEN_CONFIG_DIR"

# -----------------------------
# Logging / utils
# -----------------------------
print_stage() {
  echo
  echo "==== $1 ===="
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

require_file() {
  [[ -f "$1" ]] || die "Missing required file: $1"
}

require_dir() {
  [[ -d "$1" ]] || die "Missing required directory: $1"
}

run_logged() {
  local experiment_name="$1"
  local seed="$2"
  shift 2
  local log_path="$LOG_DIR/${experiment_name}_${seed}.log"
  echo "[$experiment_name][$seed] $*"
  "$@" >"$log_path" 2>&1
}

write_yaml_list() {
  local key="$1"
  shift
  echo "$key:"
  for item in "$@"; do
    echo "  - $item"
  done
}

# -----------------------------
# Language context
# -----------------------------
set_language_context() {
  local language="$1"
  case "$language" in
    en)
      TASK_A_TRAIN=("splits/task_a_en_train.jsonl")
      TASK_A_DEV=("splits/task_a_en_dev.jsonl")
      TASK_C_TRAIN=("splits/task_c_en_train.jsonl")
      TASK_C_DEV=("splits/task_c_en_dev.jsonl")
      TEST_FILES=("processed/task_a_test_en.jsonl" "processed/task_c_test_en.jsonl")
      CUE_MODEL="microsoft/deberta-v3-large"
      SUBTLE_MODEL="roberta-large"
      STUDENT_MODEL="microsoft/deberta-v3-base"
      ROUTER_SCOPE="shared"
      ;;
    ar)
      TASK_A_TRAIN=("splits/task_a_ar_train.jsonl")
      TASK_A_DEV=("splits/task_a_ar_dev.jsonl")
      TASK_C_TRAIN=("splits/task_c_ar_train.jsonl")
      TASK_C_DEV=("splits/task_c_ar_dev.jsonl")
      TEST_FILES=("processed/task_a_test_ar.jsonl" "processed/task_c_test_ar.jsonl")
      CUE_MODEL="xlm-roberta-large"
      SUBTLE_MODEL="xlm-roberta-large"
      STUDENT_MODEL="xlm-roberta-base"
      ROUTER_SCOPE="shared"
      ;;
    multi)
      TASK_A_TRAIN=("splits/task_a_en_train.jsonl" "splits/task_a_ar_train.jsonl")
      TASK_A_DEV=("splits/task_a_en_dev.jsonl" "splits/task_a_ar_dev.jsonl")
      TASK_C_TRAIN=("splits/task_c_en_train.jsonl" "splits/task_c_ar_train.jsonl")
      TASK_C_DEV=("splits/task_c_en_dev.jsonl" "splits/task_c_ar_dev.jsonl")
      TEST_FILES=(
        "processed/task_a_test_en.jsonl"
        "processed/task_a_test_ar.jsonl"
        "processed/task_c_test_en.jsonl"
        "processed/task_c_test_ar.jsonl"
      )
      CUE_MODEL="xlm-roberta-large"
      SUBTLE_MODEL="xlm-roberta-large"
      STUDENT_MODEL="xlm-roberta-base"
      ROUTER_SCOPE="shared"
      ;;
    *)
      die "Unsupported language mode: $language"
      ;;
  esac
  PAIR_MODEL="xlm-roberta-large"
}

# -----------------------------
# Config generation
# -----------------------------
create_teacher_config() {
  local config_path="$1"
  local experiment_name="$2"
  local task="$3"
  local model_name="$4"
  local output_dir_rel="$5"
  local teacher_role="$6"
  local specialization_enabled="$7"
  shift 7

  local train_count="$1"
  shift
  local train_files=("${@:1:$train_count}")
  shift "$train_count"
  local dev_files=("$@")

  mkdir -p "$(dirname "$config_path")"

  {
    echo "experiment_name: $experiment_name"
    echo "task: $task"
    echo "model_name: $model_name"
    write_yaml_list "train_files" "${train_files[@]}"
    write_yaml_list "dev_files" "${dev_files[@]}"
    echo "output_dir: $output_dir_rel"
    echo "seed: $PRIMARY_SEED"
    echo "device: auto"

    if [[ "$task" == "task_c" ]]; then
      echo "max_length: 192"
      echo "learning_rate: 2.0e-5"
      echo "num_epochs: 4"
      echo "dev_metric: accuracy"
      echo "ranking_loss_weight: 0.2"
      echo "ranking_output: true"
      echo "enable_swapped_pairs: $specialization_enabled"
      echo "enable_hard_negatives: $specialization_enabled"
      echo "hard_negative_ratio: 0.5"
    else
      echo "max_length: 128"
      echo "learning_rate: 1.5e-5"
      echo "num_epochs: 3"
      echo "dev_metric: sarcastic_f1"
      echo "ranking_loss_weight: 0.0"
      echo "ranking_output: false"
      echo "enable_swapped_pairs: false"
      echo "enable_hard_negatives: false"
      echo "hard_negative_ratio: 0.0"
    fi

    echo "train_batch_size: 8"
    echo "eval_batch_size: 16"
    echo "weight_decay: 0.01"
    echo "warmup_ratio: 0.1"
    echo "grad_accumulation_steps: 2"
    echo "max_grad_norm: 1.0"
    echo "mixed_precision: true"
    echo "save_hidden_representations: true"
    echo "save_logits: true"
    echo "save_predictions: true"
    echo "save_diagnostics: true"
    echo "use_class_weighting: true"
    echo "log_prediction_diagnostics: true"
    echo "num_labels: 2"
    echo "teacher_role: $teacher_role"
    echo "specialization_enabled: $specialization_enabled"

    if [[ "$teacher_role" == "cue" || "$teacher_role" == "subtle" ]]; then
      echo "specialization_strength: 1.25"
    else
      echo "specialization_strength: 1.0"
    fi

    echo "baseline_confidence_path:"
  } > "$config_path"
}

transform_router_outputs() {
  local source_path="$1"
  local target_path="$2"
  local mode="$3"

  mkdir -p "$(dirname "$target_path")"
  "$PYTHON_BIN" - "$source_path" "$target_path" "$mode" <<'PY'
import json, sys
source, target, mode = sys.argv[1:]
with open(source, "r", encoding="utf-8") as src, open(target, "w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        weights = row["router_weights"]
        if mode == "uniform":
            row["router_weights"] = {"cue": 1/3, "subtle": 1/3, "pair": 1/3}
        elif mode == "hard":
            top = max(weights, key=weights.get)
            row["router_weights"] = {name: float(name == top) for name in weights}
        else:
            raise ValueError(mode)
        dst.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
}

materialize_ensemble_predictions() {
  local router_path="$1"
  local output_path="$2"
  local mode="$3"

  mkdir -p "$(dirname "$output_path")"
  "$PYTHON_BIN" - "$router_path" "$output_path" "$mode" <<'PY'
import json, sys
router_path, output_path, mode = sys.argv[1:]
with open(router_path, "r", encoding="utf-8") as src, open(output_path, "w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        ensemble = row["ensemble"][mode]
        out = {
            "id": row["id"],
            "task": row["task"],
            "label": row.get("label"),
            "language": row.get("language"),
            "prediction": ensemble["prediction"],
            "logits": ensemble["probs"],
        }
        dst.write(json.dumps(out, ensure_ascii=False) + "\n")
PY
}

# -----------------------------
# Training helpers
# -----------------------------
train_teacher_for_language() {
  local language="$1"
  local role="$2"
  local task="$3"
  local model_name="$4"
  local specialization_enabled="$5"

  local config_path="$GEN_CONFIG_DIR/teachers/${language}_${role}_${task}.yaml"
  local output_rel="results/teachers/${language}/${role}"

  if [[ "$task" == "task_a" ]]; then
    create_teacher_config \
      "$config_path" "${language}_${role}_${task}" "$task" "$model_name" "$output_rel" "$role" "$specialization_enabled" \
      "${#TASK_A_TRAIN[@]}" "${TASK_A_TRAIN[@]}" "${TASK_A_DEV[@]}"
  else
    create_teacher_config \
      "$config_path" "${language}_${role}_${task}" "$task" "$model_name" "$output_rel" "$role" "$specialization_enabled" \
      "${#TASK_C_TRAIN[@]}" "${TASK_C_TRAIN[@]}" "${TASK_C_DEV[@]}"
  fi

  for seed in $SEEDS; do
    local log_name="${role}_teacher_${language}"
    run_logged "$log_name" "$seed" \
      "$PYTHON_BIN" "$PROJECT_ROOT/training/train_teacher.py" \
      --config "$config_path" \
      --seed "$seed" \
      --output-dir "results/teachers/${language}/${role}/${seed}"
  done
}

train_router_for_language() {
  local language="$1"

  for seed in $SEEDS; do
    require_dir "$OUTPUT_DIR/teachers/${language}/cue/${seed}/best_checkpoint"
    require_dir "$OUTPUT_DIR/teachers/${language}/subtle/${seed}/best_checkpoint"
    require_dir "$OUTPUT_DIR/teachers/${language}/pair/${seed}/best_checkpoint"

    run_logged "router_${language}" "$seed" \
      "$PYTHON_BIN" "$PROJECT_ROOT/training/train_router.py" \
      --task-scope "$ROUTER_SCOPE" \
      --train-files "${TASK_A_TRAIN[@]}" "${TASK_C_TRAIN[@]}" \
      --dev-files "${TASK_A_DEV[@]}" "${TASK_C_DEV[@]}" \
      --test-files "${TEST_FILES[@]}" \
      --cue-checkpoint "results/teachers/${language}/cue/${seed}/best_checkpoint" \
      --subtle-checkpoint "results/teachers/${language}/subtle/${seed}/best_checkpoint" \
      --pair-checkpoint "results/teachers/${language}/pair/${seed}/best_checkpoint" \
      --output-dir "results/router/${language}/${seed}" \
      --seed "$seed" \
      --device auto
  done
}

train_student_variant() {
  local experiment_group="$1"
  local language="$2"
  local seed="$3"
  local output_rel="$4"
  local router_train="$5"
  local router_dev="$6"
  local model_name="$7"
  local enable_rank="$8"
  local enable_route="$9"
  local enable_repr="${10}"
  local enable_kd="${11}"
  local task_mode="${12}"

  local cmd=(
    "$PYTHON_BIN" "$PROJECT_ROOT/training/train_student.py"
    --experiment-name "${experiment_group}_${language}_seed${seed}"
    --model-name "$model_name"
    --task-mode "$task_mode"
    --output-dir "$output_rel"
    --seed "$seed"
    --device auto
    --mixed-precision
    --kd-temperature 2.0
    --ranking-margin 0.2
    --semantic-projection-dim 256
    --lambda-hard-a 1.0
    --lambda-hard-c 1.0
    --lambda-kd-a 1.0
    --lambda-kd-c 1.0
    --lambda-rank-c 0.2
    --lambda-route 0.2
    --lambda-repr 0.1
    --train-files
  )

  if [[ "$task_mode" == "task_a" ]]; then
    cmd+=("${TASK_A_TRAIN[@]}" --dev-files "${TASK_A_DEV[@]}")
  elif [[ "$task_mode" == "task_c" ]]; then
    cmd+=("${TASK_C_TRAIN[@]}" --dev-files "${TASK_C_DEV[@]}")
  else
    cmd+=("${TASK_A_TRAIN[@]}" "${TASK_C_TRAIN[@]}" --dev-files "${TASK_A_DEV[@]}" "${TASK_C_DEV[@]}")
  fi

  if [[ "$enable_rank" == "1" && "$task_mode" != "task_a" ]]; then
    cmd+=(--enable-task-c-ranking --ranking-loss-weight 0.2)
  else
    cmd+=(--disable-rank-c)
  fi

  if [[ "$enable_route" == "1" ]]; then
    cmd+=(--enable-routing-head --routing-loss-weight 0.2)
  else
    cmd+=(--disable-route)
  fi

  if [[ "$enable_repr" != "1" || "$task_mode" == "task_c" ]]; then
    cmd+=(--disable-repr)
  fi

  if [[ "$enable_kd" != "1" ]]; then
    cmd+=(--disable-kd-a --disable-kd-c)
  fi

  if [[ -n "$router_train" && -n "$router_dev" ]]; then
    cmd+=(--train-router-outputs "$router_train" --dev-router-outputs "$router_dev")
  fi

  run_logged "${experiment_group}_${language}" "$seed" "${cmd[@]}"
}

# -----------------------------
# Data preparation
# -----------------------------
if [[ "$RUN_DATA_PREP" == "1" ]]; then
  print_stage "DATA PREPARATION"

  require_file "$PROJECT_ROOT/train/train.En.csv"
  require_file "$PROJECT_ROOT/train/train.Ar.csv"
  require_file "$PROJECT_ROOT/test/task_A_En_test.csv"
  require_file "$PROJECT_ROOT/test/task_A_Ar_test.csv"
  require_file "$PROJECT_ROOT/test/task_C_En_test.csv"
  require_file "$PROJECT_ROOT/test/task_C_Ar_test.csv"

  if [[ ! -f "$DATA_DIR/task_a_train.jsonl" || ! -f "$DATA_DIR/task_c_train.jsonl" ]]; then
    run_logged "data_prepare" "$PRIMARY_SEED" "$PYTHON_BIN" "$PROJECT_ROOT/data/unified_sarcasm_loader.py"
  else
    echo "Processed data already exists. Skipping normalization."
  fi

  run_logged "create_splits" "$PRIMARY_SEED" "$PYTHON_BIN" "$PROJECT_ROOT/scripts/create_splits.py" --seed "$PRIMARY_SEED"
  run_logged "check_splits" "$PRIMARY_SEED" "$PYTHON_BIN" "$PROJECT_ROOT/scripts/check_splits.py"
fi

# -----------------------------
# Teachers
# -----------------------------
if [[ "$RUN_TEACHERS" == "1" ]]; then
  print_stage "TRAINING TEACHERS"
  for language in $LANGUAGES; do
    set_language_context "$language"
    train_teacher_for_language "$language" "cue" "task_a" "$CUE_MODEL" "true"
    train_teacher_for_language "$language" "subtle" "task_a" "$SUBTLE_MODEL" "true"
    train_teacher_for_language "$language" "pair" "task_c" "$PAIR_MODEL" "true"
  done
fi

# -----------------------------
# Router
# -----------------------------
if [[ "$RUN_ROUTER" == "1" ]]; then
  print_stage "TRAINING ROUTER"
  for language in $LANGUAGES; do
    set_language_context "$language"
    train_router_for_language "$language"
  done
fi

# -----------------------------
# Baselines
# -----------------------------
if [[ "$RUN_BASELINES" == "1" ]]; then
  print_stage "RUNNING BASELINES"
  for language in $LANGUAGES; do
    set_language_context "$language"
    for seed in $SEEDS; do
      require_file "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl"
      require_file "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl"

      uniform_router_train="$OUTPUT_DIR/baselines/_router_uniform/${language}/${seed}/train_router_outputs.jsonl"
      uniform_router_dev="$OUTPUT_DIR/baselines/_router_uniform/${language}/${seed}/dev_router_outputs.jsonl"

      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl" "$uniform_router_train" "uniform"
      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl" "$uniform_router_dev" "uniform"

      train_student_variant "single_model_baseline" "$language" "$seed" \
        "results/baselines/single_model/${language}/${seed}" \
        "" "" "xlm-roberta-large" "0" "0" "0" "0" "joint"

      mkdir -p "$OUTPUT_DIR/baselines/logit_ensemble/${language}/${seed}"
      materialize_ensemble_predictions \
        "$uniform_router_dev" \
        "$OUTPUT_DIR/baselines/logit_ensemble/${language}/${seed}/validation_predictions.jsonl" \
        "uniform"

      train_student_variant "vanilla_kd_student" "$language" "$seed" \
        "results/baselines/vanilla_kd/${language}/${seed}" \
        "results/baselines/_router_uniform/${language}/${seed}/train_router_outputs.jsonl" \
        "results/baselines/_router_uniform/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "0" "0" "0" "1" "joint"
    done
  done
fi

# -----------------------------
# Hybrid experiments
# -----------------------------
if [[ "$RUN_HYBRID" == "1" ]]; then
  print_stage "RUNNING HYBRID STUDENT EXPERIMENTS"
  for language in $LANGUAGES; do
    set_language_context "$language"
    for seed in $SEEDS; do
      require_file "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl"
      require_file "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl"

      train_student_variant "student_kd" "$language" "$seed" \
        "results/hybrid/student_kd/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "0" "0" "0" "1" "joint"

      train_student_variant "student_kd_rank" "$language" "$seed" \
        "results/hybrid/student_kd_rank/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "0" "0" "1" "joint"

      train_student_variant "student_kd_route" "$language" "$seed" \
        "results/hybrid/student_kd_route/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "0" "1" "0" "1" "joint"

      train_student_variant "student_kd_repr" "$language" "$seed" \
        "results/hybrid/student_kd_repr/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "0" "0" "1" "1" "joint"

      train_student_variant "full_hybrid" "$language" "$seed" \
        "results/hybrid/full_hybrid/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "1" "1" "1" "joint"
    done
  done
fi

# -----------------------------
# Ablations
# -----------------------------
if [[ "$RUN_ABLATIONS" == "1" ]]; then
  print_stage "RUNNING ABLATION STUDIES"

  for language in $LANGUAGES; do
    set_language_context "$language"

    for seed in $SEEDS; do
      require_file "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl"
      require_file "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl"

      uniform_train="$OUTPUT_DIR/ablations/no_router/${language}/${seed}/train_router_outputs.jsonl"
      uniform_dev="$OUTPUT_DIR/ablations/no_router/${language}/${seed}/dev_router_outputs.jsonl"
      hard_train="$OUTPUT_DIR/ablations/hard_routing/${language}/${seed}/train_router_outputs.jsonl"
      hard_dev="$OUTPUT_DIR/ablations/hard_routing/${language}/${seed}/dev_router_outputs.jsonl"

      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl" "$uniform_train" "uniform"
      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl" "$uniform_dev" "uniform"
      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/train_router_outputs.jsonl" "$hard_train" "hard"
      transform_router_outputs "$OUTPUT_DIR/router/${language}/${seed}/dev_router_outputs.jsonl" "$hard_dev" "hard"

      train_student_variant "no_router" "$language" "$seed" \
        "results/ablations/no_router/${language}/${seed}" \
        "results/ablations/no_router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/ablations/no_router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "0" "1" "1" "joint"

      train_student_variant "no_rank_loss" "$language" "$seed" \
        "results/ablations/no_rank_loss/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "0" "1" "1" "1" "joint"

      train_student_variant "no_repr_align" "$language" "$seed" \
        "results/ablations/no_repr_align/${language}/${seed}" \
        "results/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "1" "0" "1" "joint"

      train_student_variant "hard_routing" "$language" "$seed" \
        "results/ablations/hard_routing/${language}/${seed}" \
        "results/ablations/hard_routing/${language}/${seed}/train_router_outputs.jsonl" \
        "results/ablations/hard_routing/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "1" "1" "1" "joint"
    done

    train_teacher_for_language "$language" "cue_no_specialization" "task_a" "$CUE_MODEL" "false"
    train_teacher_for_language "$language" "subtle_no_specialization" "task_a" "$SUBTLE_MODEL" "false"
    train_teacher_for_language "$language" "pair_no_specialization" "task_c" "$PAIR_MODEL" "false"
  done

  for language in $LANGUAGES; do
    set_language_context "$language"

    for seed in $SEEDS; do
      require_dir "$OUTPUT_DIR/teachers/${language}/cue_no_specialization/${seed}/best_checkpoint"
      require_dir "$OUTPUT_DIR/teachers/${language}/subtle_no_specialization/${seed}/best_checkpoint"
      require_dir "$OUTPUT_DIR/teachers/${language}/pair_no_specialization/${seed}/best_checkpoint"

      run_logged "router_no_specialization_${language}" "$seed" \
        "$PYTHON_BIN" "$PROJECT_ROOT/training/train_router.py" \
        --task-scope "$ROUTER_SCOPE" \
        --train-files "${TASK_A_TRAIN[@]}" "${TASK_C_TRAIN[@]}" \
        --dev-files "${TASK_A_DEV[@]}" "${TASK_C_DEV[@]}" \
        --test-files "${TEST_FILES[@]}" \
        --cue-checkpoint "results/teachers/${language}/cue_no_specialization/${seed}/best_checkpoint" \
        --subtle-checkpoint "results/teachers/${language}/subtle_no_specialization/${seed}/best_checkpoint" \
        --pair-checkpoint "results/teachers/${language}/pair_no_specialization/${seed}/best_checkpoint" \
        --output-dir "results/ablations/no_specialization/router/${language}/${seed}" \
        --seed "$seed" \
        --device auto

      train_student_variant "no_specialization" "$language" "$seed" \
        "results/ablations/no_specialization/${language}/${seed}" \
        "results/ablations/no_specialization/router/${language}/${seed}/train_router_outputs.jsonl" \
        "results/ablations/no_specialization/router/${language}/${seed}/dev_router_outputs.jsonl" \
        "$STUDENT_MODEL" "1" "1" "1" "1" "joint"
    done
  done
fi

# -----------------------------
# Evaluation
# -----------------------------
if [[ "$RUN_EVAL" == "1" ]]; then
  print_stage "EVALUATION"

  mkdir -p "$OUTPUT_DIR/eval" "$REPORT_DIR"
  EVAL_ARGS=()

  for language in $LANGUAGES; do
    EVAL_ARGS+=(--system "full_hybrid_${language}=results/hybrid/full_hybrid/${language}/${PRIMARY_SEED}")
    EVAL_ARGS+=(--router-system "full_hybrid_${language}=results/router/${language}/${PRIMARY_SEED}/dev_router_outputs.jsonl")
  done

  run_logged "evaluate_hybrid" "$PRIMARY_SEED" \
    "$PYTHON_BIN" "$PROJECT_ROOT/evaluation/evaluate_hybrid.py" \
    "${EVAL_ARGS[@]}" \
    --results-root results \
    --report-dir "reports/final_hybrid_eval"

  cp "$REPORT_DIR/final_hybrid_eval/metrics.json" "$OUTPUT_DIR/final_metrics.json"

  run_logged "aggregate_results" "$PRIMARY_SEED" \
    "$PYTHON_BIN" "$PROJECT_ROOT/scripts/aggregate_results.py" \
    --input "$OUTPUT_DIR" \
    --output "$OUTPUT_DIR/summary.csv"

  run_logged "generate_report" "$PRIMARY_SEED" \
    "$PYTHON_BIN" "$PROJECT_ROOT/scripts/generate_report.py" \
    --results "$OUTPUT_DIR" \
    --output "$REPORT_DIR/final_report.md"
fi

print_stage "DONE"
echo "All requested stages completed."