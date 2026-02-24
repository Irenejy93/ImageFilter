"""
05_merge_and_deploy.py
LoRA 모델 merge → 기존 모델 백업 → vLLM 재시작

실행 (GPU 서버):
  python 05_merge_and_deploy.py \
    --new-model ./4b-qlora-trial2 \
    --config config.prod.yaml

  # 배포 경로 직접 지정
  python 05_merge_and_deploy.py \
    --new-model ./4b-qlora-trial2 \
    --deploy-path /home/ailab/models/qwen3-vl-4b \
    --compose-file docker-compose-vllm.yml
"""

import argparse
import shutil
import subprocess
import yaml
from datetime import datetime
from pathlib import Path

from unsloth import FastVisionModel

# ── 기본 설정 ──────────────────────────────────────────────
DEFAULT_DEPLOY_PATH  = '/home/ailab/models/qwen3-vl-4b'
DEFAULT_BACKUP_ROOT  = '/home/ailab/models/backups'
DEFAULT_COMPOSE_FILE = 'docker-compose-vllm.yml'
# ──────────────────────────────────────────────────────────


def backup_old_model(deploy_path: Path, backup_root: Path) -> Path:
    """기존 모델 백업"""
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_path = backup_root / f"qwen3-vl-4b_backup_{ts}"
    backup_root.mkdir(parents=True, exist_ok=True)

    if deploy_path.exists():
        print(f"[BACKUP] {deploy_path} → {backup_path}")
        shutil.copytree(deploy_path, backup_path)
        print(f"[BACKUP] 완료")
    else:
        print(f"[BACKUP] 기존 모델 없음, 백업 스킵")
        backup_path = None

    return backup_path


def merge_lora(new_model_path: str, merged_output: Path):
    """LoRA → merged 모델 저장"""
    print(f"\n[MERGE] LoRA merge 시작: {new_model_path}")
    model, tokenizer = FastVisionModel.from_pretrained(
        new_model_path,
        load_in_4bit=True,
    )
    merged_output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(
        str(merged_output),
        tokenizer,
        save_method='merged_16bit',
    )
    print(f"[MERGE] 완료 → {merged_output}")

    import torch
    del model, tokenizer
    torch.cuda.empty_cache()


def deploy_model(merged_output: Path, deploy_path: Path):
    """merged 모델을 운영 경로로 이동"""
    print(f"\n[DEPLOY] {merged_output} → {deploy_path}")
    if deploy_path.exists():
        shutil.rmtree(deploy_path)
    shutil.copytree(merged_output, deploy_path)
    print(f"[DEPLOY] 완료")


def restart_vllm(compose_file: str):
    """vLLM 컨테이너 재시작"""
    print(f"\n[vLLM] 재시작 중... ({compose_file})")
    result = subprocess.run(
        ['docker', 'compose', '-f', compose_file, 'restart', 'vllm_image_filter'],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("[vLLM] 재시작 완료")
    else:
        print(f"[vLLM] 재시작 실패:\n{result.stderr}")
        raise RuntimeError("vLLM 재시작 실패")


def wait_for_vllm(base_url: str, timeout: int = 60):
    """vLLM 헬스체크 대기"""
    import time, urllib.request
    health_url = base_url.replace('/v1', '/health')
    print(f"[vLLM] 헬스체크 대기 중... ({health_url})")
    for i in range(timeout):
        try:
            urllib.request.urlopen(health_url, timeout=2)
            print(f"[vLLM] 정상 기동 확인 ({i+1}초)")
            return True
        except Exception:
            time.sleep(1)
    print("[vLLM] 헬스체크 타임아웃")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--new-model',    required=True, help='신 모델 경로 (LoRA output dir)')
    parser.add_argument('--config',       default='config.prod.yaml')
    parser.add_argument('--deploy-path',  default=DEFAULT_DEPLOY_PATH)
    parser.add_argument('--backup-root',  default=DEFAULT_BACKUP_ROOT)
    parser.add_argument('--compose-file', default=DEFAULT_COMPOSE_FILE)
    parser.add_argument('--skip-backup',  action='store_true', help='백업 스킵')
    args = parser.parse_args()

    with open(args.config, encoding='utf-8') as f:
        conf = yaml.safe_load(f)

    deploy_path  = Path(args.deploy_path)
    backup_root  = Path(args.backup_root)
    merged_path  = Path(args.new_model) / 'merged'

    # 1. 기존 모델 백업
    if not args.skip_backup:
        backup_path = backup_old_model(deploy_path, backup_root)

    # 2. LoRA merge
    merge_lora(args.new_model, merged_path)

    # 3. 운영 경로 배포
    deploy_model(merged_path, deploy_path)

    # 4. vLLM 재시작
    restart_vllm(args.compose_file)

    # 5. 헬스체크
    base_url = conf.get('vllm', {}).get('base_url', 'http://localhost:8000/v1')
    healthy = wait_for_vllm(base_url)

    if healthy:
        print("\n✅ 배포 완료! 새 모델이 운영 중입니다.")
    else:
        print("\n⚠️  vLLM 응답 없음. 로그 확인 필요:")
        print(f"  docker compose -f {args.compose_file} logs vllm_image_filter")
        if not args.skip_backup:
            print(f"\n롤백 필요 시:")
            print(f"  python 05_merge_and_deploy.py --new-model {backup_path} --skip-backup")


if __name__ == '__main__':
    main()
