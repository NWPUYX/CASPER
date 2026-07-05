# CASPER Project Makefile

.PHONY: help data train-phase1 train-phase2 train-phase3 eval clean

help:
	@echo "CASPER Project Commands:"
	@echo "  make data           - Prepare simulation dataset"
	@echo "  make train-phase1   - Phase 1: MISE pre-training"
	@echo "  make train-phase2   - Phase 2: OSMB + TG-Causal training"
	@echo "  make train-phase3   - Phase 3: End-to-end fine-tuning"
	@echo "  make eval           - Run evaluation"
	@echo "  make clean          - Clean experiment outputs"

data:
	bash scripts/prepare_data.sh data/raw/simulation data/processed

train-phase1:
	python scripts/run_phase1.py \
		--config configs/phase1_mise.yaml \
		--exp-dir experiments/phase1

train-phase2:
	python scripts/run_phase2.py \
		--config configs/phase2_memory_causal.yaml \
		--exp-dir experiments/phase2 \
		--pretrained-mise experiments/phase1/checkpoints/best.pt

train-phase3:
	python scripts/run_phase3.py \
		--config configs/phase3_end2end.yaml \
		--exp-dir experiments/phase3

eval:
	python -m pytest tests/ -v

clean:
	rm -rf experiments/phase1/*
	rm -rf experiments/phase2/*
	rm -rf experiments/phase3/*
	@echo "Cleaned experiment outputs"
