# 복막투석 재택관리 위험도 분류 (PD Risk Triage)

재택 복막투석 환자가 앱으로 보낸 메시지를 최근 외래 CBC result, PC cath사진과 함께 판단해 5단계 위험도로 stratify하는 모델입니다.

설계 문서: [docs/DESIGN.md](docs/DESIGN.md) (위험도 정의, 규칙, 데이터 계획, 평가, 배포 안전)

## 5단계 위험도

| 등급 | 조치 |
|---|---|
| Highest | 즉시 외래/당직 의료진과 연결 필요 |
| High | 다음 날 아침 외래 간호사 연결 및 주변 의원 방문 강력 권고 |
| Moderate | 3일 이내 주변 의원 방문 권고|
| Mild | 앱 내 교육 동영상 시청 권고|
| No risk | 투석 관리 위험성과 관련 없는 질문 |

## 구조

```
메시지 ──┬─> 규칙 안전장치 (red flag) ───────────────┐
         └─> KLUE-RoBERTa ──┐                        ├─> final stratification = max(규칙, 모델)
recent CBC result ──> MLP (+경과일) ──┼─> late fusion ─> 순서형 헤드 ┘
PD cath image ─> ResNet-18 ────┘   (input loss는 masking)
```

## 파일

| 파일 | 역할 |
|---|---|
| `src/labels.py` | 5단계 risk stratification과 조치 |
| `src/red_flags.py` | rule-based 안전장치 |
| `src/dataset.py` | record load , patient partition, CBC normalization, Dataset |
| `src/model.py` | 텍스트·CBC·이미지 인코더 + 순서형 헤드 |
| `src/losses.py` | 과소분류 가중 순서형 손실 |
| `src/train.py` | 학습, 보정, 임계값 조정, 테스트 평가 |
| `src/predict.py` | 규칙 + 모델을 합친 최종 판정 |
| `src/pretrain_text.py` | 공개 메시지 긴급도 데이터로 텍스트 인코더 사전학습 |
| `src/pretrain_image.py` | 공개 피부 감염 사진으로 이미지 인코더 사전학습 |
| `src/synthetic.py` | 파이프라인 확인용 합성 데이터 |
| `tests/test_red_flags.py` | 규칙 단위 테스트 |

## 데이터 형식

```json
{"patient_id": "P0001", "message": "출구부가 빨갛고 진물이 나요", "label": 3,
 "cbc": {"WBC": 9.8, "NEUT_PCT": 78, "LYMPH_PCT": 15, "HB": 10.2, "HCT": 31, "PLT": 240},
 "cbc_days_ago": 21, "image_path": "images/P0001_20261201.jpg"}
```

## 실행

```bash
pip install -r requirements.txt
python -m pytest tests/

# 합성 데이터로 파이프라인 확인 (성능 평가용 아님)
python -m src.synthetic --out data/synthetic.jsonl
python -m src.train --data data/synthetic.jsonl --out results/ --epochs 1

python -m src.predict --results results/ --message "투석액이 뿌옇게 나와요"
```

## 공개 데이터로 사전학습

인코더만 공개 데이터로 사전학습하고, 위험도 분류는 병원 데이터로 fine tuning + evaluation.

| 단계 | 데이터 | 배우는 것 | 주의 |
|---|---|---|---|
| 텍스트 사전학습 | [PMR-Bench](https://arxiv.org/abs/2601.13178) (환자 포털 메시지, 6단계 긴급도) | 메시지 긴급도의 순서 | 영어. 한국어로 번역하거나 다국어 인코더 사용 |
| 이미지 사전학습 | [DFUC2021](https://arxiv.org/abs/2104.03068) (당뇨발 궤양, 감염·허혈 라벨) | 발적·분비물 같은 감염 소견 | 출구부와 모양이 달라 사전학습용으로만 사용 |
| 미세조정·평가 | 병원 데이터 (수집 예정) | 5단계 위험도 | 성능은 이 단계 결과로만 보고 |

```bash
# 1a. text encoder (PMR-Bench는 1이 가장 긴급하므로 --most-urgent-is-low)
python -m src.pretrain_text --data data/pmr_reddit.jsonl --text-col message --label-col urgency \
    --num-levels 6 --most-urgent-is-low --text-model xlm-roberta-base --out pretrained/text_encoder

# 1b. image encoder (클래스별 폴더 구조)
python -m src.pretrain_image --data data/dfuc2021/train --out pretrained/image_backbone.pt

# 2. 위험도 모델 fine tuning
python -m src.train --data data/messages.jsonl --image-root data/ --out results/ \
    --text-model pretrained/text_encoder --image-weights pretrained/image_backbone.pt
```

데이터셋별 열 이름과 이용 조건(신청 절차, 라이선스)은 받은 뒤 확인해야 합니다.

## 평가 지표

정확도보다 **과소분류**를 먼저 봅니다. `results/metrics.json`에 규칙 + 모델 결과와 모델 단독 결과를 함께 저장합니다.

- Highest 민감도
- 과소분류율 (전체, 등급별)
- 2단계 이상 과소분류 건수 (목표 0건)
- 과대분류율
- 가중 카파, macro-F1
