# ImageFilter Project Memory

## 프로젝트 개요

- 모델: Qwen3-VL-**4B** (학습/서빙 모두 4B, 8B 아님)
- 서빙: vLLM 0.11.0, L40S 48GB, GPU utilization 0.5 (~24GB)
- 이미지 크기: 256×256 (학습/서빙 동일, 512 테스트는 재학습 세트로 해야 의미있음)
- vLLM 모델 출력: JSON `{"normality": "normal"/"abnormal", "category": "카테고리명"}`
- 로그: `/log` 폴더 일별 .log 파일

## 카테고리 (현재 운영)

```python
# imagemodel.py label2id / code2label 모두 동일
{'00':'정상', '01':'음란', '03':'차별비하', '04':'광고', '05':'불법', '06':'개인정보', '07':'정치'}
# 폭력(02) 제거됨 / 개인정보(06)는 유지
```

## 전체 파이프라인 (완성)

```
[주 1회]
01_s3_download_new.py          S3 신규 이미지 다운 → review_queue/날짜/
03.predict_local_image.py      모델 예측 + [라벨]uuid 파일명 변환  (--input 인자)
[수동] 현업 메일 발송
[현업 검토 후 폴더 반환: "1 정상/", "2 음란/" 형식]
02_ingest_reviewed.py          80% → data_filtered/, 20% → golden_dataset/
00.build_image_dataset_v3.ipynb  데이터셋 재빌드 + HF 업로드

[재학습]
03.update_model.py             재학습 (output: ./trial2, JSON 포맷 출력)
04_evaluate_compare.py         신/구 모델 비교 → 기준 통과 시 자동 배포
05_merge_and_deploy.py         LoRA merge → 백업 → vLLM 재시작
```

배포 기준: accuracy ≥ 구모델, 모든 클래스 F1 ≥ 0.75, 클래스별 하락 ≤ 5%
롤백: `/home/ailab/models/backups/` 에 타임스탬프별 자동 백업

## 운영 서빙 구조

- `Kafka_serving/ImageClassifier.py` : Kafka consumer/producer 메인 러너
- `Kafka_serving/imagemodel.py` : vLLM OpenAI client 래퍼 (Qwen3VL)
- `Kafka_serving/imageloader.py` : S3 이미지 로딩 + base64 인코딩
- ImageFilter/ 에 위 3개 파일 복사됨
- **수정 시 반드시 먼저 물어볼 것**

## 환경 설정

- Python 3.13 venv: `.venv/`
- VS Code: `.vscode/settings.json`, `launch.json` 완료
- Continue 확장 + Gemini Flash (`~/.continue/config.yaml`)
- S3 키: `.env` + `config.prod.yaml` (git 제외)
- `01_s3_download_new.py` dotenv 로 S3 설정 로드

## 운영 개선 예정

- vLLM `--max-model-len 4096 → 2048` + `--enable-chunked-prefill` 적용 필요
