# 관상동맥 CT 기반 병변별 FFR 예측 (FFR-CT)

관상동맥 CT 혈관조영술(CCTA)과 성별·나이·HbA1c·Hb만으로 협착 병변을 찾고, 각 병변의 FFR을 예측하는 모델입니다. 침습적 FFR 측정이 꼭 필요한 환자를 가려내는 보조 도구를 목표로 합니다.

> 설계·구현 단계입니다. 분할은 공개 데이터로 학습할 수 있습니다. 침습적 FFR이 부족하면 CFD 시뮬레이션 FFR로 먼저 학습하고, 침습적 FFR로 미세조정·평가합니다. 기하 처리와 CFD는 합성 혈관으로만 테스트했습니다.

설계 문서: [docs/DESIGN.md](docs/DESIGN.md)

## 파이프라인

```
CCTA ─> 1 분할·라벨링 ─> 2 중심선·20구역 ─> 3 병변 검출 ─> 4 병변별 FFR 예측 ─> 보고서
        (LM+LAD/LCX/RCA)   (혈관당 등길이)    (측정 협착률≥40%)   (패치 CNN + MLP)
                                                         임상정보 ─┘
```

1. **분할·라벨링**: 3D U-Net으로 관상동맥 전체를 분할한 뒤, 해부학 규칙으로 LM+LAD, LCX, RCA를 나눕니다. 왼쪽에 있는 트리가 좌관상동맥이고, 좌주간부 근처에서 갈라지는 두 경로 중 앞쪽으로 끝나는 쪽이 LAD입니다.
2. **중심선·20구역**: 혈관마다 주행 중심선을 구하고 실제 길이(mm) 기준으로 20등분합니다. 구역마다 최소·평균 반지름, 석회화 비율을 계산합니다.
3. **병변 검출**: 혈관의 정상 테이퍼를 로버스트 선형 추세로 추정하고, 측정 직경 협착률 40% 이상인 연속 구역을 병변으로 묶습니다.
4. **병변별 FFR**: 병변 중심의 직선화(curved planar) 3D 패치 + 형태 특징(협착률, MLD, 길이, 원위부 혈관량 등) + 임상정보로 FFR 값과 FFR ≤ 0.80 확률을 함께 예측합니다.

침습적 FFR은 보통 병변 원위부 한두 지점에서만 측정하므로, 20구역 전체가 아니라 **검출된 병변의 FFR만** 학습·예측합니다.

## 라벨: 침습 FFR과 CFD FFR

| 라벨 | 얻는 방법 | 쓰임 |
|---|---|---|
| 침습적 FFR | 시술 기록의 측정값을 같은 혈관의 검출 병변에 매칭 | 미세조정, 최종 평가 |
| CFD FFR | `src/cfd_ffr.py`의 축약(1D) CFD: 점성 손실 + 협착 뒤 확장 손실, 곁가지 유량 감소, 미세혈관 저항 | 대량 사전학습 (20구역 FFR 곡선도 함께 저장) |

CFD 라벨로 잰 성능은 시뮬레이션과의 일치도이지 임상 정확도가 아닙니다. 보고하는 성능은 침습적 FFR 결과뿐입니다.

## 안전 설계

- **회색지대**: 예측 FFR이 0.75~0.85이거나 분할·라벨링 경고가 있으면 "침습적 FFR 권고"로 보고합니다.
- **놓친 유의 협착 우선**: 모델 선택 기준은 위음성(유의 협착을 정상으로 판단) 수가 먼저, 오차는 그다음입니다.
- **환자 단위 분할**: 한 환자의 병변이 학습과 평가에 섞이지 않습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `src/config.py` | 혈관 이름, 구역 수, 협착·FFR 기준 |
| `src/segmentation.py` | 3D U-Net 분할 학습·추론 (MONAI) |
| `src/vessel_labeling.py` | LM+LAD, LCX, RCA 분리 |
| `src/centerline.py` | 중심선, 반지름, 20개 등길이 구역 |
| `src/lesion.py` | 협착률과 병변 검출 |
| `src/features.py` | 직선화 패치, 형태·임상 특징 |
| `src/pipeline.py` | CT + 분할 → 병변별 모델 입력 |
| `src/cfd_ffr.py` | 축약(1D) CFD로 혈관을 따라 FFR 계산 |
| `src/extract.py` | 침습 FFR 매칭 또는 CFD 라벨로 학습 데이터 생성 |
| `src/ffr_model.py` | FFR 회귀 + 분류 모델과 손실 |
| `src/train_ffr.py` | 학습·평가 |
| `src/metrics.py` | MAE, AUC, 민감도·특이도, 위음성, 회색지대 지표 |
| `src/predict.py` | CT 한 건의 병변별 FFR 보고서 |
| `src/synthetic.py` | 협착이 들어간 합성 혈관 |
| `tests/test_geometry.py` | 합성 혈관 기하 테스트 |
| `tests/test_cfd.py` | 합성 혈관 CFD 테스트 |

## 실행

```bash
pip install -r requirements.txt
python -m pytest tests/

# 1. 분할 (ImageCAS 등, CSV 열: image, label)
python -m src.segmentation train --pairs data/seg_pairs.csv --out models/seg.pt
python -m src.segmentation infer --image ct.nii.gz --model models/seg.pt --out mask.nii.gz

# 2. 학습 데이터 생성 (cases.csv: case_id,image,mask,sex,age,hba1c,hb / ffr.csv: case_id,vessel,ffr,segment)
python -m src.extract --cases data/cases.csv --ffr data/ffr.csv --out data/records

# 2-1. (침습 FFR이 부족할 때) CFD 라벨 생성
python -m src.extract --cases data/cases.csv --label-source cfd --out data/records_cfd

# 3. FFR 모델 학습·평가 (CFD 사전학습 → 침습 FFR 미세조정)
python -m src.train_ffr --records data/records_cfd/records.jsonl --out results_cfd/
python -m src.train_ffr --records data/records/records.jsonl --out results/ --init results_cfd/ffr_model.pt

# 4. 보고서
python -m src.predict --image ct.nii.gz --mask mask.nii.gz --results results/ --sex M --age 63 --hba1c 6.8 --hb 13.1
```

## 데이터

| 데이터 | 쓰임 |
|---|---|
| [ImageCAS](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT) (CCTA 약 1,000건, 관상동맥 분할) | 분할 학습 |
| [ASOCA](https://asoca.grand-challenge.org/) (정상 20 + 질환 20건, 분할·중심선) | 분할·중심선 검증 |
| 병원 데이터 (CCTA + 침습적 FFR + 임상정보, 확보 예정) | 병변 검출·FFR 학습과 평가 |

이용 조건과 라이선스는 각 데이터셋에서 확인해야 합니다.

## 한계

- 혈관 자동 라벨링은 ramus, 분리된 LAD/LCX 입구 같은 해부학 변이에서 틀릴 수 있습니다. 경고가 뜬 사례는 사람이 확인해야 합니다.
- 0.5 mm 복셀에서는 심한 협착이 덜 좁게 측정됩니다. 그래서 측정 협착률 40%를 후보 기준으로 쓰며, 이 값은 판독의 라벨로 보정해야 합니다. 합성 테스트에서는 정상 혈관 오검출 0건, 원위부 50% 협착 1건 미검출이었습니다.
- CFD FFR은 내강 해상도에 민감합니다. 합성 혈관의 80% 협착이 0.5 mm 복셀에서는 FFR 0.96, 0.3 mm에서는 0.65로 계산됐습니다. CFD 라벨은 0.3 mm 이하로 분할한 내강에서 계산하고, 충혈 유속 같은 경계조건은 침습적 FFR로 보정해야 합니다.
- 협착 기준, 회색지대, 손실 가중치는 초안이며 심장내과 확정이 필요합니다.
- 시술 결정에 영향을 주는 진단 보조 소프트웨어이므로 의료기기 해당 여부 검토가 필요합니다.
