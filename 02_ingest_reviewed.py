"""
02_ingest_reviewed.py
현업 검토 결과 폴더 → data_filtered/ (학습용) + golden_dataset/ (검증용) 분리

현업 반환 폴더 구조:
  reviewed_input/YYYY-MM-DD/
    1 정상/
    2 음란/
    3 차별비하/
    4 광고/
    5 불법/
    6 정치/

실행:
  python 02_ingest_reviewed.py --input ./reviewed_input/2026-02-24
  python 02_ingest_reviewed.py --input ./reviewed_input/2026-02-24 --dry-run
  python 02_ingest_reviewed.py --input ./reviewed_input/2026-02-24 --golden-ratio 0.2
"""

import argparse
import random
import shutil
import csv
from pathlib import Path
from datetime import datetime

# ── 레이블 매핑 (현업 폴더명 → data_filtered 폴더) ───────
# imagemodel.py CANONICAL 과 동일하게 맞춤
LABEL_TO_DATAFILTERED = {
    '정상':   '00_정상',
    '음란':   '01_음란',
    '차별비하': '03_차별비하',
    '광고':   '04_광고',
    '불법':   '05_불법',
    '정치':   '07_정치',
}
# ──────────────────────────────────────────────────────────

DATA_FILTERED  = Path('./data_filtered')
GOLDEN_DIR     = Path('./golden_dataset')
LOG_CSV        = Path('./ingest_log.csv')
IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def extract_label(folder_name: str) -> str:
    """'1 정상' → '정상', '2 음란' → '음란' """
    parts = folder_name.strip().split(' ', 1)
    return parts[1].strip() if len(parts) == 2 else folder_name.strip()


def split_images(images: list, golden_ratio: float) -> tuple[list, list]:
    """이미지 목록을 train/golden 으로 분리"""
    if golden_ratio <= 0:
        return images, []
    shuffled = images.copy()
    random.shuffle(shuffled)
    n_golden = max(1, int(len(shuffled) * golden_ratio))
    return shuffled[n_golden:], shuffled[:n_golden]


def ingest(reviewed_dir: Path, golden_ratio: float = 0.2, dry_run: bool = False, seed: int = 42):
    if not reviewed_dir.exists():
        print(f"[ERROR] 경로 없음: {reviewed_dir}")
        return

    random.seed(seed)
    log_rows = []
    stats = {'train': 0, 'golden': 0, 'unknown': 0}

    for category_dir in sorted(reviewed_dir.iterdir()):
        if not category_dir.is_dir():
            continue

        label = extract_label(category_dir.name)

        if label not in LABEL_TO_DATAFILTERED:
            print(f"[WARN] 알 수 없는 라벨: '{label}' — 건너뜀")
            stats['unknown'] += 1
            continue

        df_folder   = LABEL_TO_DATAFILTERED[label]
        train_dest  = DATA_FILTERED / df_folder
        golden_dest = GOLDEN_DIR / df_folder

        images = [f for f in category_dir.iterdir() if f.suffix.lower() in IMG_EXTENSIONS]
        train_imgs, golden_imgs = split_images(images, golden_ratio)

        print(f"\n[{label}] 전체 {len(images)}개 → train {len(train_imgs)} / golden {len(golden_imgs)}")

        for img, dest_root, split in [(i, train_dest, 'train') for i in train_imgs] + \
                                     [(i, golden_dest, 'golden') for i in golden_imgs]:
            dest = dest_root / img.name
            if dest.exists():
                dest = dest_root / f"{img.stem}_dup{datetime.now().strftime('%H%M%S%f')}{img.suffix}"

            if not dry_run:
                dest_root.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, dest)

            log_rows.append({
                'date':    datetime.now().strftime('%Y-%m-%d'),
                'source':  str(img),
                'dest':    str(dest),
                'label':   label,
                'split':   split,
                'dry_run': dry_run,
            })

            stats[split] += 1
            tag = '[TRAIN]' if split == 'train' else '[GOLDEN]'
            print(f"  {tag} {img.name} → {dest_root.name}/")

    # 로그 CSV 기록
    if log_rows and not dry_run:
        write_header = not LOG_CSV.exists()
        with open(LOG_CSV, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
            if write_header:
                writer.writeheader()
            writer.writerows(log_rows)
        print(f"\n로그 기록: {LOG_CSV}")

    prefix = '[DRY-RUN] ' if dry_run else ''
    print(f"\n{prefix}완료 | train {stats['train']} | golden {stats['golden']} | unknown {stats['unknown']}")
    print(f"  학습용  → {DATA_FILTERED}/")
    print(f"  검증용  → {GOLDEN_DIR}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',        required=True, help='현업 검토 결과 폴더 경로')
    parser.add_argument('--golden-ratio', type=float, default=0.2, help='golden dataset 비율 (default: 0.2)')
    parser.add_argument('--seed',         type=int, default=42, help='랜덤 시드')
    parser.add_argument('--dry-run',      action='store_true', help='실제 복사 없이 결과만 출력')
    args = parser.parse_args()

    ingest(Path(args.input), golden_ratio=args.golden_ratio, dry_run=args.dry_run, seed=args.seed)


if __name__ == '__main__':
    main()
