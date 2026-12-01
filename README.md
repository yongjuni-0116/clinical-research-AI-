# healthcare AI experiences

제가 임상 현장의 문제/연구를 머신러닝으로 풀어 온 작업들을 공개 가능한 형태로 정리한 저장소입니다.

> **이 저장소에 대해**
> 이 저장소 내의 프로젝트들은 세브란스 연구사업 프로젝트 및 VUNO, Humanscape 개발자 재직중 제가 담당했던 프로젝트를 바탕으로 합니다.
> 원본 코드와 데이터는 병원/회사 자산이고 환자 정보가 포함되어 있어 공개가 불가하기에,
> 같은 접근법을 공개 의료 데이터셋으로 재구현하여 한 공간에 모두 모아 정리했습니다.

---

## 프로젝트 요약

| 프로젝트 | 임상 문제 | 방법 | 데이터 (재구현) |
|---|---|---|---|
| ICU 패혈증 조기 예측 | 패혈증 발생 전 고위험 환자 조기 식별 | Graph Convolutional Network (PyTorch) | PhysioNet/CinC Challenge 2019 |
| 복막투석 재택관리 위험도 분류 | 재택 복막투석 환자 앱 내 메세지로 위험도 분류 및 의료진 조기 개입 여부 결정 | rule-based + multimodal transformer-based encoder(text·CBC·pd cath image) classification | synthetic data로 파이프라인 확인 |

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

## 복막투석 재택관리 위험도 분류

### 문제 정의
- 재택 복막투석 환자에게 복막염이나 출구부 감염은 빨리 발견할수록 예후가 좋습니다.
- 목표: 환자가 앱으로 보낸 메시지를 최근 외래 CBC, 카테터 출구부 사진과 함께 판단해 5단계 위험도로 분류하고 의료진 연결 시점을 정합니다.

| 등급 | 조치 |
|---|---|
| Highest | 즉시 외래 의료진과 전화 연결 |
| High | 다음 날 아침 외래 간호사 연결 및 주변 의원 방문 |
| Moderate | 빠른 시일 내 주변 의원 방문 |
| Mild | 앱 내 교육 동영상 시청 및 메모 |
| No risk | 위험성과 관련 없는 질문 |

### 방법
- 규칙 안전장치: 투석액 혼탁, 복통 + 발열 등 응급 신호는 모델과 무관하게 최소 등급을 강제
- 모델: KLUE-RoBERTa(메시지) + MLP(CBC) + ResNet-18(출구부 사진), late fusion, 순서형 분류
- 실제보다 낮게 분류하는 오류에 더 큰 벌점, CBC·사진이 없어도 동작
- 최종 등급 = max(규칙, 모델)

### 현재 상태
- 설계와 코드 구현 완료, 규칙 단위 테스트 통과
- 학습 데이터 수집 전으로, 성능 결과는 아직 없습니다. 등급 기준과 규칙은 신장내과 임상팀 검토가 필요합니다.

---

## 기술 스택
Python· PyTorch 
