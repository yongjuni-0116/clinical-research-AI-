# healthcare AI experiences

안녕하십니까, 이번 세브란스병원 영상의학과 전공의로 지원하게 된 장용준 입니다. 
이 곳은 제가 임상 현장의 문제/연구를 머신러닝으로 풀어 온 코드와 설계 문서를 설명과 더불어 공개 가능한 형태로 새롭게 정리한 저장소입니다.

> **이 저장소에 대해**
> 이 저장소 내의 프로젝트들은 세브란스 연구사업 프로젝트 및 의료 인공지능 스타트업 VUNO 개발자 재직중 제가 담당했던 프로젝트를 바탕으로 합니다. 원본 코드와 데이터는 병원/회사 자산이고 환자 정보가 포함되어 있어 공개가 불가하기에, 같은 접근법을 공개 의료 데이터셋으로 재구현하여 한 공간에 모두 모아 정리했습니다.

---

## 프로젝트 요약

| 프로젝트 | 임상 문제 | 방법 | 데이터 (재구현) |
|---|---|---|---|
| ICU 패혈증 조기 예측 | 패혈증 발생 전 고위험 환자 조기 식별 | Graph Convolutional Network (PyTorch) | PhysioNet/CinC Challenge 2019 |
| 복막투석 재택관리 위험도 분류 | 재택 복막투석 환자 앱 내 메세지로 위험도 분류 및 의료진 조기 개입 여부 결정 | rule-based + multimodal transformer-based encoder(text·CBC·pd cath image) classification | synthetic data로 파이프라인 확인 |
| 관상동맥 CT 기반 병변별 FFR 예측 | 침습적 FFR 없이 Conary CT와 환자 혈액검사 결과 바탕으로 FFR 예측 | 3D U-Net segmentation + 혈관당 20구역 stenosis detection + patch CNN·MLP FFR prediction, CFD simulation labeling | ImageCAS(segmentation)|

---

## ICU 패혈증 조기 예측

### 문제 정의
ICU 환자의 v/s, CBC, oximetry 수치로 **6시간 전** 패혈증 발생을 예측하는 모델을 만들었습니다.

### 데이터
- 출처: Sepsis Prediction Dataset, PhysioNet Computing in Cardiology Challenge 2019
- 입력: 챌린지에서 제공한 시간별 변수 그대로 사용 (v/s, CBC, oximetry)
- 라벨 정의: 데이터셋 내 SepsisLabel, Sepsis-3 기준 그대로 사용

### 방법
- 모델: Graph Convolutional Network (GCN)
- 결측치 처리: 학습 데이터 내 가장 유사한 환자 데이터를 기준으로 interpolation

---

## 복막투석 재택관리 위험도 분류

### 문제 정의
본 개발작업은 본과 4학년 당시 SHRC 연구비 지원사업에 선정되어 진행한 연구과제 속 세부 프로젝트 중 하나였습니다.
세브란스 신장내과(김형우 교수님) 소속 복막 투석 환자의 자가 관리를 돕는 앱 및 의료진용 PC 프로그램을 만들어 재택 관리에서의 효용을 컨조인트 분석하는 연구를 진행했습니다. 그 앱의 내부 기능으로, 환자가 앱으로 보낸 메시지를 최근 외래 CBC, 카테터 출구부 사진과 함께 판단해 5단계 위험도로 분류하고 의료진 연결 시점을 정하기 위한 모델을 만들었습니다.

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

---

## 관상동맥 CT 기반 병변별 FFR 예측

### 문제 정의
본 개발작업은 본과 2학년 당시 세브란스 심장내과 김중선 교수님께서 진행하신 선택과목 "바이오공학 기반 심혈관 스텐트 디자인" 당시 진행했던 연구입니다. stent insertion 전 협착 정도를 판단하는 FFR은 CT angiography를 통해 아데노신으로 최대 혈류 상태를 만든 뒤, stenosis 전후의 압력 비율 측정해 판단합니다. 해당 침습적 시술 대신, 관상동맥 CT와 성별·나이·Hb만으로 stenosis 병변 별 FFR을 예측해, 침습적 FFR이 꼭 필요한 환자를 가려내는 모델을 설계하였습니다. 


### 데이터
ImageCAS (CCTA 약 1,000건, 관상동맥 분할)	분할 학습
ASOCA (정상 20 + 질환 20건, 분할·중심선)	분할·중심선 검증
병원 데이터 (CCTA + 침습적 FFR + 임상정보, 확보 예정)	병변 검출·FFR 학습과 평가

### 방법
- 관상동맥 분할(3D U-Net) 후 해부학 규칙으로 LM+LAD, LCX, RCA 분리
- 혈관마다 중심선을 20개 등길이 구역으로 나누고, 협착 구역을 병변으로 검출
- 병변별 직선화 CT 패치 + 형태 특징 + 임상정보로 FFR 값과 FFR ≤ 0.80 확률 예측
- 침습적 FFR이 부족하면 CFD(Ansys, 전산유체역학프로그램)로 계산한 FFR로 사전학습 후 침습 FFR로 미세조정·평가
- 예측 FFR 0.75~0.85(grey area)는 침습적 FFR 권고

---

## 기술 스택
Python· PyTorch 
