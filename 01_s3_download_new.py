"""
01_s3_download_new.py
S3 community 버킷에서 신규 이미지만 다운로드 (LastModified 기준)
주 1회 실행 → review_queue/YYYY-MM-DD/ 에 저장
"""

import os
import json
import boto3
import urllib3
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ── 설정 ──────────────────────────────────────────────
ENDPOINT_URL  = os.getenv('S3_ENDPOINT_URL')
ACCESS_KEY    = os.getenv('S3_ACCESS_KEY')
SECRET_KEY    = os.getenv('S3_SECRET_KEY')
BUCKET        = os.getenv('S3_BUCKET', 'community')
DOWNLOAD_ROOT = Path('./review_queue')
STATE_FILE    = Path('./last_download_state.json')
# ──────────────────────────────────────────────────────


def get_s3_client():
    return boto3.client(
        's3',
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        verify=False
    )


def load_last_run() -> datetime:
    """이전 실행 시각 불러오기 (없으면 epoch 반환)"""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            ts = json.load(f).get('last_run')
        return datetime.fromisoformat(ts)
    return datetime(2000, 1, 1, tzinfo=timezone.utc)


def save_last_run(dt: datetime):
    with open(STATE_FILE, 'w') as f:
        json.dump({'last_run': dt.isoformat()}, f)


def list_new_objects(s3_client, since: datetime) -> list[dict]:
    """LastModified > since 인 객체만 수집 (pagination 포함)"""
    new_objects = []
    paginator = s3_client.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=BUCKET):
        for obj in page.get('Contents', []):
            if obj['LastModified'] > since:
                new_objects.append(obj)
    return new_objects


def download_objects(s3_client, objects: list[dict], dest_dir: Path) -> list[str]:
    """객체 다운로드 → 성공한 key 목록 반환"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for obj in objects:
        key = obj['Key']
        filename = key.split('/')[-1]   # key 마지막 부분을 파일명으로
        img_path = dest_dir / filename
        try:
            s3_client.download_file(BUCKET, key, str(img_path))
            downloaded.append(key)
            print(f"[OK] {key} → {img_path}")
        except Exception as e:
            print(f"[FAIL] {key}: {e}")
    return downloaded


def main():
    last_run = load_last_run()
    run_time = datetime.now(tz=timezone.utc)
    print(f"이전 실행: {last_run.isoformat()}")
    print(f"현재 실행: {run_time.isoformat()}")

    s3_client = get_s3_client()

    print(f"\nS3 [{BUCKET}] 에서 신규 객체 조회 중...")
    new_objects = list_new_objects(s3_client, since=last_run)
    print(f"신규 이미지: {len(new_objects)}개")

    if not new_objects:
        print("다운로드할 이미지 없음.")
        return

    today_str = run_time.strftime('%Y-%m-%d')
    dest_dir = DOWNLOAD_ROOT / today_str
    downloaded = download_objects(s3_client, new_objects, dest_dir)

    save_last_run(run_time)
    print(f"\n완료: {len(downloaded)}/{len(new_objects)}개 다운로드 → {dest_dir}")


if __name__ == '__main__':
    main()
