# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

An image content moderation pipeline that fine-tunes **Qwen3-VL-8B** (vision-language model) via Unsloth + LoRA to classify images into **8 Korean content categories**:
`normal(00_정상)`, `음란(01_음란)`, `차별비하(03_차별비하)`, `광고(04_광고)`, `불법(05_불법)`, `개인정보(06_개인정보)`, `정치(07_정치)`

> Note: `02_주식리딩` may also appear in older notebooks/datasets. Local data uses Korean-prefixed directory names (`00_정상`, `01_음란`, etc.).

## Infrastructure

**Training Docker** (`docker-compose.yaml`):
- `modelbuilder` container: `trainer:1.0` image, GPU device 3, Jupyter on port `8787→8888`, working dir `/ailab/Projects`
- `qdrant` container: vector DB on port `6333`
- Both on `airflow_networks` (external)

**Production vLLM Docker** (`docker-compose-vllm.yml`):
- `vllm_image_filter` container: `vllm:0.11.0` image, GPU 3, API port `18000→8000`
- Model: `/home/ailab/models/qwen3-vl-4b`, served as `chatroom_image_filter`
- Key vLLM args: `--max-model-len 4096 --gpu-memory-utilization 0.4 --kv-cache-dtype fp8-e5m2 --limit-mm-per-prompt '{"image":1,"video":0}'`

Start training env: `docker compose up -d`
Start vLLM server: `docker compose -f docker-compose-vllm.yml up -d`

**Runtime environment** (inside container / remote GPU server):
- NVIDIA A100-SXM4-80GB, CUDA 8.0, Torch 2.6+cu124 (or 2.9+cu128)
- Python 3.12, Unsloth 2025.11.x, transformers 4.57.x, trl 0.22.2, vLLM 0.11.0

## Notebooks (Workflow Order)

### 00. `00.build_image_dataset_v3.ipynb` — Dataset Pipeline
Builds from `data_filtered/` (Korean-prefix imagefolder format).

Key differences from v2:
- **8 classes** including `06_개인정보`
- `normality` is now **string** `'normal'`/`'abnormal'` (not int 0/1), detected by `'00' in label_name`
- Normal class boosted by **50%** hard negatives (was 20%)
- `주식리딩` and `차별비하` oversampled at **80%** of max (was 40-60%)
- New `safe_stratified_split()` function handles edge cases (classes with 1-2 samples)
- Uploads to `irene93/hatred_image_dataset_AUG_v3`

Load command:
```python
ds = load_dataset("imagefolder", data_dir='data_filtered', drop_labels=False)["train"]
id2label = {str(i): name for i, name in enumerate(ds.features["label"].names)}
# → {'0': '00_정상', '1': '01_음란', '2': '03_차별비하', '3': '04_광고', '4': '05_불법', '5': '06_개인정보', '6': '07_정치'}
```

### 00. `00.build_normal_imageset.ipynb` — 정상 이미지 수집
정상(`00_정상`) 클래스 이미지 수집 및 전처리 유틸리티.

### 00. `00.gpt_image_categorycheck.ipynb` — GPT 라벨 검증
GPT-4V를 이용해 라벨 의심 이미지를 검증.

### 01. `01.Qwen3_VL_(8B)_Vision-sft.ipynb` — Fine-tuning
Fine-tunes `unsloth/Qwen3-VL-8B-Instruct` (4-bit QLoRA).

Key settings:
- Dataset: `irene93/hatred_image_dataset_v3` (2896 train / 161 val / 161 test)
- **LoRA: r=16**, alpha=16
- Batch: 64 per device, grad_accum=4 → effective batch 256
- **Max steps: 300**, lr: 2e-4
- Output dir: `8b-qlora-longinst-trial1`
- Instruction format: **long descriptive** with per-category definitions

Current instruction template:
```python
instruction0 = """주어진 이미지를 아래 7개 카테고리 중 하나로 분류하세요.
[카테고리]
normal : 아래 6개 범주에 해당하지 않는 모든 일반 이미지
광고  : 특정 제품·서비스의 구매/사용을 유도하거나 홍보하는 이미지
불법  : 카지노, 코인, 불법도박, 퇴폐업소 등 불법/사행성 콘텐츠
음란  : 노골적 또는 암시적 성적 표현을 묘사하는 이미지
정치  : 한국 정치인/정당/슬로건/캐릭터/풍자 이미지
주식리딩방 : 주식 리딩방·투자 리딩방 가입/참여/유도 이미지
차별비하  : 특정 집단을 차별·비하·조롱하는 이미지
[출력 규칙]
- 위 7개 중 **정확히 하나만** 출력
- **카테고리명만 출력** (이유·설명·기타 텍스트 금지)"""
```

Output format: **single category label** (not JSON).

### 02. `02.metric-calculation.ipynb` — Evaluation
Uses Unsloth `FastVisionModel.from_pretrained()` + sklearn metrics.

### 02. `02.vllm_inference-2.ipynb` — Production Inference
vLLM batch inference using merged model at `qwen4B-lora/`.

### Utilities
- `불법이미지필터.ipynb` — 불법 이미지 필터링 유틸리티
- `file_move.ipynb` — 데이터 파일 정리 유틸리티

## Directory Structure

```
ImageFilter/
├── 노트북
│   ├── 00.build_image_dataset_v3.ipynb   # 데이터셋 구축 (최신)
│   ├── 00.build_normal_imageset.ipynb     # 정상 이미지 수집
│   ├── 00.gpt_image_categorycheck.ipynb  # GPT 라벨 검증
│   ├── 01.Qwen3_VL_(8B)_Vision-sft.ipynb # SFT 학습 (최신)
│   ├── 02.metric-calculation.ipynb        # 평가 메트릭
│   ├── 02.vllm_inference-2.ipynb          # vLLM 추론
│   ├── 불법이미지필터.ipynb                # 불법 이미지 필터 유틸
│   └── file_move.ipynb                    # 파일 정리 유틸
├── 인프라
│   ├── docker-compose.yaml               # 학습용 Docker (training env)
│   ├── docker-compose-vllm.yml           # vLLM 서빙용 Docker
│   └── dockerfile                        # 컨테이너 빌드 파일
├── 데이터
│   ├── data_filtered/                    # 메인 이미지 데이터 (한글 prefix 폴더)
│   ├── data_filtered.zip                 # 백업 zip
│   ├── data_filtered_hold/               # 홀드아웃 데이터
│   ├── data_raw.zip                      # 원본 데이터
│   ├── data_revised_v1/                  # 수정 데이터 v1
│   ├── dataset/, dataset_processed/      # 처리된 데이터셋
│   └── 키움증권_이미지_데이터_1차전달/    # 원천 데이터
├── 분석 자료
│   ├── failed_cases.csv, failed_cases2.csv
│   ├── feminism_candidate.txt, nonpol.txt, nonreading.txt
│   └── hatred_image_dataset/README.md
└── CLAUDE.md
```

## Label Mapping

**Current (v3, local data):**
```python
# id2label from data_filtered/ imagefolder
{'0': '00_정상', '1': '01_음란', '2': '03_차별비하', '3': '04_광고', '4': '05_불법', '5': '06_개인정보', '6': '07_정치'}
```

**HF dataset labels (v3 published):**
```python
label2id = {'normal': '0', '광고': '1', '불법': '2', '음란': '3', '정치': '4', '주식리딩': '5', '차별비하': '6'}
```

> Earlier dataset versions used longer names (`불법_허위광고`, `음란_성적`, `주식리딩방`). The local `data_filtered/` uses `00_`-prefix names. The published HF datasets normalize these.

## Data Augmentation Strategy

**Text-heavy classes** (차별비하, 정치, 주식리딩, 광고, 불법): minor rotation (±5°) + sharpness/contrast only — no flipping (preserves OCR readability)

**Visual classes** (normal, 음란): horizontal flip, conditional vertical flip, color/brightness variation

**Oversampling ratios** (of max-class count):
- normal: 100% + 50% hard negatives
- 주식리딩, 차별비하: 80%
- 정치: 60%
- others: 60%

## HuggingFace Datasets

| ID | Description |
|----|-------------|
| `irene93/hatred_image_dataset_v0` | Initial dataset, 49400 train / 455 val / 455 test |
| `irene93/hatred_image_dataset_v2` | Used in vllm inference notebook |
| `irene93/hatred_image_dataset_v3` | Current training dataset (2896/161/161) |
| `irene93/hatred_image_dataset_AUG_v3` | Augmented version of v3 |

## Key Known Issues

- `normality` values changed type: old datasets use int (0/1), new code uses string (`'normal'`/`'abnormal'`). Check before mixing.
- `label` column absent if imagefolder subdirs aren't recognized — use `drop_labels=False` and `download_mode="force_redownload"`.
- `개인정보` class exists in local `data_filtered/` but may be absent in older published HF datasets.
- PIL ZeroDivisionError patch for TIFF files must be applied before any image loading.
- `TOKENIZERS_PARALLELISM=false` must be set before training to avoid fork warnings.
- `safe_stratified_split()` is required when any class has fewer than ~10 samples (e.g. `개인정보` with 300 images after filtering).
