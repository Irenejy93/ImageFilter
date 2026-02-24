"""
04_evaluate_compare.py
golden_dataset/ 로 신/구 모델 성능 비교 후 배포 여부 결정

- 구 모델: 현재 vLLM API 호출 (imagemodel.py Qwen3VL)
- 신 모델: Unsloth FastVisionModel 직접 추론

실행 (GPU 서버):
  python 04_evaluate_compare.py \
    --golden-dir ./golden_dataset \
    --new-model ./4b-qlora-trial2 \
    --config config.prod.yaml

  # 기준 통과 시 자동 배포까지
  python 04_evaluate_compare.py \
    --golden-dir ./golden_dataset \
    --new-model ./4b-qlora-trial2 \
    --config config.prod.yaml \
    --auto-deploy
"""

import argparse
import json
import io
import base64
import subprocess
from pathlib import Path
from datetime import datetime

import yaml
import torch
from PIL import Image
from sklearn.metrics import classification_report, accuracy_score
from unsloth import FastVisionModel

from imagemodel import Qwen3VL

# ── 배포 기준 (threshold) ─────────────────────────────────
THRESHOLDS = {
    'accuracy':       0.0,    # 신 모델 accuracy ≥ 구 모델 accuracy
    'min_class_f1':  0.75,    # 모든 클래스 F1 ≥ 0.75
    'max_drop_f1':   0.05,    # 구 대비 클래스별 F1 하락 ≤ 5%
}
# ──────────────────────────────────────────────────────────

LABEL2ID = {'정상': 0, '음란': 1, '차별비하': 3, '광고': 4, '불법': 5, '개인정보': 6, '정치': 7}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}

INSTRUCTION = (
    "이 이미지의 시각적 요소와 텍스트의 내용을 분석하여 분류하세요.\n"
    "abnormal 일 경우 [음란, 차별비하, 광고, 불법, 정치] 중 category를 판별하세요.\n"
    '결과는 반드시 JSON으로만 출력: {"normality": "normal/abnormal", "category": "카테고리명"}'
)


def load_golden_dataset(golden_dir: Path) -> list[dict]:
    """golden_dataset/ 에서 이미지 경로와 정답 레이블 로드"""
    samples = []
    for cat_dir in sorted(golden_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        # 폴더명에서 레이블 추출 (00_정상 → 정상)
        folder = cat_dir.name
        label = folder.split('_', 1)[1] if '_' in folder else folder
        if label not in LABEL2ID:
            print(f"[WARN] 알 수 없는 레이블: {folder}")
            continue
        for img_path in cat_dir.iterdir():
            if img_path.suffix.lower() in IMG_EXTENSIONS:
                samples.append({'path': img_path, 'true_label': label, 'true_id': LABEL2ID[label]})
    print(f"Golden dataset: {len(samples)}개")
    return samples


def encode_image(img: Image.Image) -> str:
    img = img.convert('RGB')
    img.thumbnail((256, 256))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{b64}"


def normalize_label(s: str) -> str:
    """모델 출력 문자열 → LABEL2ID 키로 정규화"""
    s = s.strip()
    if s in LABEL2ID:
        return s
    for label in LABEL2ID:
        if label in s:
            return label
    return '정상'  # fallback


# ── 구 모델 추론 (vLLM API) ───────────────────────────────
def evaluate_old_model(samples: list[dict], conf: dict) -> list[str]:
    print("\n[구 모델] vLLM API 추론 중...")
    import logging
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger('old_model')

    model = Qwen3VL(logger=logger, conf=conf)
    preds = []
    for i, s in enumerate(samples):
        try:
            img = Image.open(s['path'])
            b64 = encode_image(img)
            result = model.predict(b64)
            preds.append(normalize_label(result.get('label', '정상')))
        except Exception as e:
            print(f"  [FAIL] {s['path'].name}: {e}")
            preds.append('정상')
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(samples)}")
    return preds


# ── 신 모델 추론 (Unsloth 직접 추론) ─────────────────────
def evaluate_new_model(samples: list[dict], model_path: str) -> list[str]:
    print(f"\n[신 모델] Unsloth 추론 중... ({model_path})")
    model, tokenizer = FastVisionModel.from_pretrained(model_path, load_in_4bit=True)
    FastVisionModel.for_inference(model)

    preds = []
    for i, s in enumerate(samples):
        try:
            img = Image.open(s['path']).convert('RGB')
            messages = [{'role': 'user', 'content': [
                {'type': 'image', 'image': img},
                {'type': 'text', 'text': INSTRUCTION},
            ]}]
            input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            inputs = tokenizer(img, input_text, return_tensors='pt').to('cuda')
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=64, temperature=0.0)
            raw = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # JSON 파싱
            import re, json_repair
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                parsed = json_repair.loads(match.group(0))
                label = normalize_label(parsed.get('category', '정상'))
            else:
                label = normalize_label(raw)
            preds.append(label)
        except Exception as e:
            print(f"  [FAIL] {s['path'].name}: {e}")
            preds.append('정상')
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(samples)}")

    del model, tokenizer
    torch.cuda.empty_cache()
    return preds


# ── 성능 비교 및 배포 판단 ────────────────────────────────
def compare_and_decide(samples, old_preds, new_preds) -> tuple[dict, bool]:
    true_labels = [s['true_label'] for s in samples]
    labels = sorted(LABEL2ID.keys())

    old_acc = accuracy_score(true_labels, old_preds)
    new_acc = accuracy_score(true_labels, new_preds)

    old_report = classification_report(true_labels, old_preds, labels=labels, output_dict=True, zero_division=0)
    new_report = classification_report(true_labels, new_preds, labels=labels, output_dict=True, zero_division=0)

    print(f"\n{'='*50}")
    print(f"{'':15} {'구 모델':>10} {'신 모델':>10} {'차이':>8}")
    print(f"{'='*50}")
    print(f"{'Accuracy':15} {old_acc:>10.3f} {new_acc:>10.3f} {new_acc-old_acc:>+8.3f}")
    print(f"{'-'*50}")
    for label in labels:
        if label in old_report and label in new_report:
            of1 = old_report[label]['f1-score']
            nf1 = new_report[label]['f1-score']
            print(f"  F1 {label:12} {of1:>10.3f} {nf1:>10.3f} {nf1-of1:>+8.3f}")
    print(f"{'='*50}")

    # 배포 기준 판단
    reasons = []
    deploy = True

    if new_acc < old_acc + THRESHOLDS['accuracy']:
        reasons.append(f"accuracy 하락: {old_acc:.3f} → {new_acc:.3f}")
        deploy = False

    for label in labels:
        if label not in new_report:
            continue
        nf1 = new_report[label]['f1-score']
        of1 = old_report.get(label, {}).get('f1-score', 0)
        if nf1 < THRESHOLDS['min_class_f1']:
            reasons.append(f"{label} F1 기준 미달: {nf1:.3f} < {THRESHOLDS['min_class_f1']}")
            deploy = False
        if of1 - nf1 > THRESHOLDS['max_drop_f1']:
            reasons.append(f"{label} F1 급락: {of1:.3f} → {nf1:.3f}")
            deploy = False

    result = {
        'timestamp':   datetime.now().isoformat(),
        'old_accuracy': old_acc,
        'new_accuracy': new_acc,
        'deploy':       deploy,
        'reasons':      reasons,
        'old_report':   old_report,
        'new_report':   new_report,
    }
    return result, deploy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--golden-dir',  required=True, help='golden_dataset/ 경로')
    parser.add_argument('--new-model',   required=True, help='신 모델 경로 (LoRA output dir)')
    parser.add_argument('--config',      default='config.prod.yaml')
    parser.add_argument('--auto-deploy', action='store_true', help='기준 통과 시 자동 배포')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        conf = yaml.safe_load(f)

    samples = load_golden_dataset(Path(args.golden_dir))
    if not samples:
        print("[ERROR] golden dataset 비어있음")
        return

    old_preds = evaluate_old_model(samples, conf)
    new_preds = evaluate_new_model(samples, args.new_model)
    result, deploy = compare_and_decide(samples, old_preds, new_preds)

    # 결과 저장
    report_path = Path(f"eval_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {report_path}")

    if deploy:
        print("\n✅ 배포 기준 통과!")
        if args.auto_deploy:
            print("→ 05_merge_and_deploy.py 실행 중...")
            subprocess.run([
                'python', '05_merge_and_deploy.py',
                '--new-model', args.new_model,
                '--config',    args.config,
            ], check=True)
        else:
            print("→ 수동 배포: python 05_merge_and_deploy.py --new-model", args.new_model)
    else:
        print("\n❌ 배포 기준 미달. 이유:")
        for r in result['reasons']:
            print(f"  - {r}")


if __name__ == '__main__':
    main()
