"""
03.predict_local_image.py
로컬 이미지에 모델 예측 실행 후 파일명 앞에 [라벨] 붙이기

실행:
  python 03.predict_local_image.py                          # 기본: ./Images/
  python 03.predict_local_image.py --input ./review_queue/2026-02-24
"""

import os
import io
import sys
import base64
import logging
import argparse
import yaml
from pathlib import Path
from PIL import Image

# ── 설정 로드 ──────────────────────────────────────────
config_path = 'config.yaml'
with open(config_path, 'r', encoding='utf-8') as f:
    conf = yaml.safe_load(f)

sys.path.append('/ailab/Projects/Community/TextModeration')
from imagemodel import Qwen3VL

# logger — runner.Log 초기화 방식에 맞게 교체
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

model = Qwen3VL(logger=logger, conf=conf)

# ── 설정 ───────────────────────────────────────────────
IMG_QUALITY = 85

code2label = {
    '00': '정상',
    '01': '음란',
    '03': '차별비하',
    '04': '광고',
    '05': '불법',
    '07': '정치',
}

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
# ──────────────────────────────────────────────────────


def encode_image(img: Image.Image) -> str:
    """PIL Image → base64 JPEG data URL"""
    img = img.convert('RGB')
    img.thumbnail((256, 256))
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=IMG_QUALITY)
    b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{b64}"


def process_images(image_dir: Path):
    image_files = [
        f for f in image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS
    ]
    print(f"대상 이미지: {len(image_files)}개 ({image_dir})")

    all_results = []
    for img_path in image_files:
        try:
            img = Image.open(img_path)
            base64_img = encode_image(img)

            result = model.predict(base64_img)
            result['image_path'] = str(img_path)
            result['label'] = code2label.get(result.get('code', ''), result.get('code', '알수없음'))

            new_name = img_path.parent / f"[{result['label']}]{img_path.name}"
            img_path.rename(new_name)
            result['new_path'] = str(new_name)

            all_results.append(result)
            print(f"[OK] {img_path.name} → {result['label']}")

        except Exception as e:
            print(f"[FAIL] {img_path.name}: {e}")

    print(f"\n완료: {len(all_results)}/{len(image_files)}개 처리")
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='./Images', help='이미지 폴더 경로')
    args = parser.parse_args()

    image_dir = Path(args.input)
    if not image_dir.exists():
        print(f"[ERROR] 경로 없음: {image_dir}")
        return

    process_images(image_dir)


if __name__ == '__main__':
    main()
