# healthcareml

임상 현장의 문제를 머신러닝으로 풀어 온 작업들을 공개 가능한 형태로 정리한 저장소입니다.

> **이 저장소에 대해**
> 이 저장소 내의 프로젝트들은 세브란스 연구사업 프로젝트 및 VUNO, Humanscape 개발자 재직중 제가 담당했던 프로젝트를 바탕으로 합니다.
> 원본 코드와 데이터는 병원/회사 자산이고 환자 정보가 포함되어 있어 공개가 불가하기에,
> 같은 접근법을 공개 데이터셋으로(주로 kaggle에서 제시한) 재구현하여 2026년에 정리했습니다.

---

## 프로젝트 요약

| 프로젝트 | 임상 문제 | 방법 | 데이터 (재구현) |
|---|---|---|---|
| ICU 패혈증 조기 예측 | 패혈증 발생 전 고위험 환자 조기 식별 | Graph Convolutional Network (PyTorch) | PhysioNet/CinC Challenge 2019 |

---

## ICU 패혈증 조기 예측

### 문제 정의
- 목표: ICU 환자의 v/s, CBC, oximetry 수치로 **6시간 전** 패혈증 발생을 예측

### 데이터
- 출처: Sepsis Prediction Dataset, PhysioNet Computing in Cardiology Challenge 2019
- 입력: 챌린지에서 제공한 시간별 변수 그대로 사용 (v/s, CBC, oximetry)
- 라벨 정의: 챌린지 제공 라벨(SepsisLabel, Sepsis-3 기준) 그대로 사용

### 방법
- 모델: Graph Convolutional Network (GCN)
- 결측치 처리: 학습 데이터 내 가장 유사한 환자 데이터를 기준으로 interpolation

### 결과
AUROC, AUPRC, 민감도, 특이도 업데이트 예정

### 한계
- 챌린지에서 주어진 변수만으로는 한계가 있었고, 정확한 조기 예측에는 훨씬 더 많고 다양한 데이터 항목이 필요하다는 것을 깨달았습니다.

---

## 기술 스택
Python· PyTorch 
