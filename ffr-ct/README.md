# 관상동맥 CT 기반 병변별 FFR 예측 (FFR-CT)

invasive 한 CT angiography를 통한 FFR 측정 대신, noninvasive한 관상동맥 CT와 성별·나이·HbA1c·Hb clinical data를 바탕으로 coronary stenosis 병변의 FFR을 예측하는 모델입니다. 


> CT angio로 측정한 FFR과 함께 coronary C가 공존하는 데이터셋이 부족하여, 데이터의 일부는 Computational fluid dynamics 시뮬레이션으로 modeling한 vessel에서 추정한 FFR를 데이터셋에 추가해 학습/평가했습니다. 

설계 문서: [docs/DESIGN.md](docs/DESIGN.md)

## 파이프라인

```
CCTA ─> 1 segmentation/labeling ─> 2 중심선·20구역 ─> 3 stenosis detection ─> 4 stenosis별 FFR prediction ─> pred.result
        (LM+LAD/LCX/RCA)   (혈관 내 길이 별 분할)    (측정 협착률≥40%)   (patch CNN + MLP)
                                                         clinical data(Sex/Age/HbA1c) ─┘
```
1. **중심선·20구역**: 혈관마다 주행 중심선을 구하고 실제 길이(mm) 기준으로 20등분합니다. 구역마다 최소·평균 반지름, 석회화 비율을 계산합니다.
2. **stenosis detection**: 혈관의 정상 테이퍼를 로버스트 선형 추세로 추정하고, 측정 직경 협착률 40% 이상인 연속 구역을 병변으로 묶습니다.
3. **stenosis별 FFR prediction**: 병변 중심의 직선화(curved planar) 3D 패치 + 형태 특징(협착률, MLD, 길이, 원위부 혈관량 등) + 임상정보로 FFR 값과 FFR ≤ 0.80 확률을 함께 예측합니다.


## 라벨: 침습 FFR과 CFD FFR

| 라벨 | 얻는 방법 | 쓰임 |
|---|---|---|
| invasive FFR | 시술 기록의 측정값을 같은 혈관의 검출 병변에 매칭 | 미세조정, 최종 평가 |
| CFD FFR | `src/cfd_ffr.py`의 축약(1D) CFD: 점성 손실 + 협착 뒤 확장 손실, 곁가지 유량 감소, 미세혈관 저항 | 대량 사전학습 (20구역 FFR 곡선도 함께 저장) |

- **grey area**: 예측 FFR이 0.75~0.85이면 "recommend invasive FFR"로 출력했습니다.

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
