# ICU 패혈증 조기 예측

PhysioNet/CinC Challenge 2019 데이터로 패혈증 발생 6시간 전을 예측하는 모델입니다.

설계 문서: [docs/DESIGN.md](docs/DESIGN.md) (데이터와 라벨, 결측치 처리, 그래프와 모델, 평가, 한계)

## 구조

```
src/
  data.py    데이터 로드, 환자 단위 분할, 결측치 보간
  graph.py   변수 간 상관관계로 그래프(인접행렬) 구성
  model.py   시간별 GCN + 시간축 GRU
  train.py   학습, 검증, 테스트 평가
```

## 파이프라인

1. **분할**: 환자 단위로 train/val/test = 70/15/15 (패혈증 발생 여부를 기준으로 stratification)
2. **결측치 보정** (학습 데이터로만 학습)
   - 환자 안에서 과거 값으로 forward fill
   - 남은 결측은 활력징후 기준으로 가장 유사한 학습 데이터 k개의 평균으로 보간 (unlabeled)
   - 그래도 남으면 학습 데이터 median
   - 원래 측정됐는지 여부(mask)를 별도 입력으로 사용
3. **그래프**: clinical variable 40개를 node로, 학습 데이터에서 correlation 높은 variable끼리 연결
4. **모델**: 매 시간 GCN 2층으로 변수 간 정보를 섞고, unidirectional GRU로 timeflow을 반영
5. **평가**: 시간 단위 AUROC, AUPRC, 그리고 검증 데이터에서 정한 임계값(Youden index)으로 테스트 민감도·특이도

## 실행

```bash
pip install -r requirements.txt
# https://physionet.org/content/challenge-2019/1.0.0/ 에서 training_setA, training_setB 다운로드
python -m src.train --data-dir data/physionet2019 --out results/
```

결과는 `results/metrics.json`에 저장.
