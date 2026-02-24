import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

from unsloth import FastVisionModel, is_bfloat16_supported
import torch
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
from datasets import load_from_disk, ClassLabel
import json

# ── 모델 로드 ─────────────────────────────────────────
model, tokenizer = FastVisionModel.from_pretrained(
    '/ailab/Projects/ImageModeration/models/qwen3-vl-4b-instruct',
    load_in_4bit=True,
    use_gradient_checkpoint='unsloth',
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layer=True,
    finetune_language_layer=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=32,
    lora_alpha=64,
    lora_dropout=0,
    bias='none',
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
    target_modules='all-linear',
)

# ── 데이터셋 로드 ──────────────────────────────────────
# 02_ingest_reviewed.py 로 data_filtered 업데이트 후
# 00.build_image_dataset_v3.ipynb 로 재빌드한 최신 데이터셋 경로
DATASET_PATH = '/ailab/Projects/ImageModeration/dataset/hatred_image_dataset_AUG_v3'

dataset = load_from_disk(DATASET_PATH)
train_dataset = dataset['train']
eval_dataset  = dataset['test']

feat = train_dataset.features.get('label')
if isinstance(feat, ClassLabel):
    id2label = {str(i): name for i, name in enumerate(feat.names)}

# ── 라벨 → 텍스트 변환 ────────────────────────────────
# label_name 예: '00_정상', '01_음란' 등
LABEL_MAP = {
    '00_정상':      '정상',
    '01_음란':      '음란',
    '03_차별비하':  '차별비하',
    '04_광고':      '광고',
    '05_불법':      '불법',
    '07_정치':      '정치',
}

def label_to_text(example):
    label_name = id2label[str(example['label'])]
    category = LABEL_MAP.get(label_name, label_name)
    normality = 'normal' if label_name == '00_정상' else 'abnormal'
    import json
    example['text'] = json.dumps(
        {'normality': normality, 'category': category},
        ensure_ascii=False
    )
    return example

train_labeled = train_dataset.map(label_to_text)
eval_labeled  = eval_dataset.map(label_to_text)

# ── 인스트럭션 ─────────────────────────────────────────
instruction = (
    "이 이미지의 시각적 요소와 텍스트 내용을 분석하여 아래 카테고리 중 하나로 분류하세요.\n"
    "[카테고리]\n"
    "정상    : 아래 5개 범주에 해당하지 않는 모든 일반 이미지\n"
    "음란    : 노골적 또는 암시적 성적 표현을 묘사하는 이미지\n"
    "차별비하: 특정 집단을 차별·비하·조롱하는 이미지\n"
    "광고    : 특정 제품·서비스의 구매/사용을 유도하거나 홍보하는 이미지\n"
    "불법    : 카지노, 코인, 불법도박, 퇴폐업소 등 불법/사행성 콘텐츠\n"
    "정치    : 한국 정치인/정당/슬로건/캐릭터/풍자 이미지\n"
    "[출력 규칙]\n"
    "- normality: 정상이면 'normal', 아니면 'abnormal'\n"
    "- category: 위 카테고리명 중 하나\n"
    '- 반드시 JSON 형식으로만 출력: {"normality": "...", "category": "..."}'
)

# ── 대화 포맷 변환 ─────────────────────────────────────
def convert_to_conversation(sample):
    try:
        img = sample['image']
        img.load()
        conversation = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text',  'text': instruction},
                    {'type': 'image', 'image': img},
                ],
            },
            {
                'role': 'assistant',
                'content': [
                    {'type': 'text', 'text': sample['text']}
                ],
            },
        ]
        return {'messages': conversation}
    except (ZeroDivisionError, OSError, Exception) as e:
        print(f'손상된 이미지 발견, skip: {e}')
        return None

train_converted = [
    data for sample in train_labeled
    if (data := convert_to_conversation(sample)) is not None
]
eval_converted = [
    data for sample in eval_labeled
    if (data := convert_to_conversation(sample)) is not None
]

# ── 학습 ──────────────────────────────────────────────
torch.set_float32_matmul_precision('high')
FastVisionModel.for_training(model)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer),
    train_dataset=train_converted,
    eval_dataset=eval_converted,
    args=SFTConfig(
        per_device_train_batch_size=64,
        gradient_accumulation_steps=2,
        warmup_steps=10,
        max_steps=1000,
        learning_rate=2e-5,
        logging_steps=5,
        optim='adamw_8bit',
        weight_decay=0.01,
        lr_scheduler_type='cosine',
        seed=42,
        output_dir='trial2',
        report_to='none',
        remove_unused_columns=False,
        dataset_text_field='',
        dataset_kwargs={'skip_prepare_dataset': True},
        max_length=2048,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=2,
        save_strategy='steps',
        save_steps=100,
        save_total_limit=3,
        save_safetensors=True,
        eval_strategy='steps',
        eval_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model='loss',
        greater_is_better=False,
    ),
)

trainer.train()
