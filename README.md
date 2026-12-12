# Hybrid Sarcasm System

This repository contains a reproducible hybrid sarcasm pipeline for:

- SemEval-style Task A sarcasm classification
- SemEval-style Task C pairwise sarcasm selection
- specialized teacher models
- a soft expert router
- a multitask student distilled from the hybrid teacher system

## Pipeline Overview

1. Build normalized datasets and caches
2. Create reproducible train/dev splits
3. Train specialized teachers
4. Train a soft router over teacher behavior
5. Distill the hybrid student
6. Evaluate, report, and run ablations

## Naming Conventions

The project uses consistent experiment names:

- `full_hybrid`
- `single_teacher_baselines`
- `vanilla_ensemble`
- `vanilla_kd_student`
- `student_kd_ranking`
- `student_kd_routing`
- `student_kd_rephrase_alignment`

Common ablation suffixes:

- `no_router`
- `hard_routing`
- `no_rank_loss`
- `no_repr_align`
- `no_specialization`
- `no_joint_training`

## Data Preparation

Build the unified dataset layer and processed caches:

```bash
python data/unified_sarcasm_loader.py
```

Create reproducible train/dev splits:

```bash
python scripts/create_splits.py --seed 13
python scripts/check_splits.py
```

## Teacher Training

Example specialized English teachers:

```bash
python training/train_teacher.py --config configs/teachers/cue_task_a_en.yaml
python training/train_teacher.py --config configs/teachers/subtle_task_a_en.yaml
python training/train_teacher.py --config configs/teachers/pair_task_c_en.yaml
```

Multilingual examples:

```bash
python training/train_teacher.py --config configs/teachers/xlmr_task_a_multilingual_specialized.yaml
python training/train_teacher.py --config configs/teachers/xlmr_task_c_multilingual.yaml
```

## Router Training

Shared router example:

```bash
python training/train_router.py \
  --task-scope shared \
  --train-files splits/task_a_en_train.jsonl splits/task_a_ar_train.jsonl splits/task_c_en_train.jsonl splits/task_c_ar_train.jsonl \
  --dev-files splits/task_a_en_dev.jsonl splits/task_a_ar_dev.jsonl splits/task_c_en_dev.jsonl splits/task_c_ar_dev.jsonl \
  --test-files processed/task_a_test_en.jsonl processed/task_a_test_ar.jsonl processed/task_c_test_en.jsonl processed/task_c_test_ar.jsonl \
  --cue-checkpoint outputs/teachers/cue_task_a_en/best_checkpoint \
  --subtle-checkpoint outputs/teachers/subtle_task_a_en/best_checkpoint \
  --pair-checkpoint outputs/teachers/xlmr_task_c_multilingual/best_checkpoint \
  --output-dir outputs/router/shared
```

## Student Distillation

Full hybrid multilingual student:

```bash
python training/train_student.py \
  --experiment-name hybrid_student_full \
  --model-name xlm-roberta-base \
  --task-mode joint \
  --train-files splits/task_a_en_train.jsonl splits/task_a_ar_train.jsonl splits/task_c_en_train.jsonl splits/task_c_ar_train.jsonl \
  --dev-files splits/task_a_en_dev.jsonl splits/task_a_ar_dev.jsonl splits/task_c_en_dev.jsonl splits/task_c_ar_dev.jsonl \
  --output-dir outputs/students/hybrid_full_xlmr \
  --mixed-precision \
  --enable-task-c-ranking \
  --enable-routing-head \
  --ranking-loss-weight 0.2 \
  --routing-loss-weight 0.2 \
  --train-router-outputs outputs/router/shared/train_router_outputs.jsonl \
  --dev-router-outputs outputs/router/shared/dev_router_outputs.jsonl \
  --kd-temperature 2.0 \
  --ranking-margin 0.2 \
  --semantic-projection-dim 256 \
  --lambda-hard-a 1.0 \
  --lambda-hard-c 1.0 \
  --lambda-kd-a 1.0 \
  --lambda-kd-c 1.0 \
  --lambda-rank-c 0.2 \
  --lambda-route 0.2 \
  --lambda-repr 0.1
```

## Evaluation

Evaluate a trained hybrid system:

```bash
python evaluation/evaluate_hybrid.py \
  --system full_hybrid=outputs/students/hybrid_full_xlmr \
  --router-system full_hybrid=outputs/router/shared/dev_router_outputs.jsonl \
  --results-root results \
  --report-dir reports/hybrid_full_eval
```

## Ablations

Use the experiment runner for grouped runs and automatic aggregation:

```bash
python scripts/run_hybrid_experiments.py \
  --groups full_hybrid vanilla_kd_student student_kd_routing student_kd_ranking student_kd_rephrase_alignment \
  --language-mode multilingual \
  --seed-count 3 \
  --execute
```

Example ablations:

```bash
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode en --seed-count 3 --no-router --execute
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode multilingual --seed-count 3 --hard-routing --execute
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode en --seed-count 3 --no-ranking-loss --execute
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode en --seed-count 3 --no-semantic-alignment --execute
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode en --seed-count 3 --no-expert-specialization --execute
python scripts/run_hybrid_experiments.py --groups full_hybrid --language-mode en --seed-count 3 --no-joint-training --execute
```

## Best Model Reproduction

Recommended best reproducible path from scratch:

```bash
python data/unified_sarcasm_loader.py
python scripts/create_splits.py --seed 13
python scripts/check_splits.py
python training/train_teacher.py --config configs/teachers/cue_task_a_en.yaml
python training/train_teacher.py --config configs/teachers/subtle_task_a_en.yaml
python training/train_teacher.py --config configs/teachers/xlmr_task_c_multilingual.yaml
python training/train_router.py \
  --task-scope shared \
  --train-files splits/task_a_en_train.jsonl splits/task_a_ar_train.jsonl splits/task_c_en_train.jsonl splits/task_c_ar_train.jsonl \
  --dev-files splits/task_a_en_dev.jsonl splits/task_a_ar_dev.jsonl splits/task_c_en_dev.jsonl splits/task_c_ar_dev.jsonl \
  --test-files processed/task_a_test_en.jsonl processed/task_a_test_ar.jsonl processed/task_c_test_en.jsonl processed/task_c_test_ar.jsonl \
  --cue-checkpoint outputs/teachers/cue_task_a_en/best_checkpoint \
  --subtle-checkpoint outputs/teachers/subtle_task_a_en/best_checkpoint \
  --pair-checkpoint outputs/teachers/xlmr_task_c_multilingual/best_checkpoint \
  --output-dir outputs/router/shared
python training/train_student.py \
  --experiment-name hybrid_student_full \
  --model-name xlm-roberta-base \
  --task-mode joint \
  --train-files splits/task_a_en_train.jsonl splits/task_a_ar_train.jsonl splits/task_c_en_train.jsonl splits/task_c_ar_train.jsonl \
  --dev-files splits/task_a_en_dev.jsonl splits/task_a_ar_dev.jsonl splits/task_c_en_dev.jsonl splits/task_c_ar_dev.jsonl \
  --output-dir outputs/students/hybrid_full_xlmr \
  --mixed-precision \
  --enable-task-c-ranking \
  --enable-routing-head \
  --ranking-loss-weight 0.2 \
  --routing-loss-weight 0.2 \
  --train-router-outputs outputs/router/shared/train_router_outputs.jsonl \
  --dev-router-outputs outputs/router/shared/dev_router_outputs.jsonl \
  --kd-temperature 2.0 \
  --ranking-margin 0.2 \
  --semantic-projection-dim 256 \
  --lambda-hard-a 1.0 \
  --lambda-hard-c 1.0 \
  --lambda-kd-a 1.0 \
  --lambda-kd-c 1.0 \
  --lambda-rank-c 0.2 \
  --lambda-route 0.2 \
  --lambda-repr 0.1
python evaluation/evaluate_hybrid.py \
  --system full_hybrid=outputs/students/hybrid_full_xlmr \
  --router-system full_hybrid=outputs/router/shared/dev_router_outputs.jsonl \
  --results-root results \
  --report-dir reports/hybrid_full_eval
```

## Developer Note

The repository is organized around stable stages:

- `data/`: normalization and expert sampling
- `scripts/`: dataset splitting and experiment launching
- `training/`: teacher, router, and student training entrypoints
- `models/`: router and hybrid student models
- `losses/`: distillation and auxiliary losses
- `evaluation/`: metrics, reports, and error analysis

The intended workflow is stage-based and file-based: each stage writes explicit artifacts that become the next stage's inputs. That keeps runs reproducible and makes debugging easier.
