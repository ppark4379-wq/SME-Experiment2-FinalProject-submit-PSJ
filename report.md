# Smart Mobility Engineering Experiment 2 Final Project Report
Student ID: 12214278
/Name: 박성준

## 1. Motivation & Introduction

본 프로젝트는 RTT(Round Trip Time) 기반 거리 측정값을 이용하여 사용자의 2차원 위치를 추정하는 localization 문제이다. 입력 데이터는 사용자별 RTT distance measurement인 `d_hat`과 18개의 base station 좌표인 `p_bs` 또는 `BS_positions`로 구성된다. 최종 출력은 각 사용자 위치를 나타내는 `p_hat`이며, shape은 반드시 `(2, num_user)`가 되어야 한다. 첫 번째 행은 x 좌표, 두 번째 행은 y 좌표를 의미한다. 사용자 수는 `d_hat.shape[1]`에서 동적으로 결정되며, 특정 사용자 수를 코드에 하드코딩하지 않는다.

초기에는 가장 기본적인 least squares 기반 localization을 baseline으로 두고 문제를 분석하였다. LS 방식은 각 base station과 추정 위치 사이의 거리와 RTT measurement 사이의 residual을 줄이는 직관적인 방법이다. 그러나 공개 데이터에서 LS baseline을 적용했을 때 일부 예측 위치가 실제 사용자 분포보다 크게 벗어나는 현상이 나타났다. 이는 모든 RTT measurement를 동일한 reliability를 가진 값으로 보고 대칭적인 residual을 최소화하는 방식만으로는 실제 measurement 특성을 충분히 반영하기 어렵다는 것을 의미한다.

공개 데이터에 대해 오프라인 분석을 수행한 결과, RTT measurement는 단순한 대칭 noise라기보다 실제 거리보다 크게 관측되는 positive range bias 성향을 보였다. 이러한 경향은 NLOS, multipath, propagation delay와 같은 RTT 측정 환경의 특성과도 연결될 수 있다. 따라서 측정값을 정확한 거리로 직접 맞추는 방식보다는, 측정값을 실제 거리에 대한 upper-bound에 가까운 값으로 해석하는 one-sided upper-bound loss가 더 적합하다고 판단하였다.

하지만 OUB-only 방식만 사용하는 것은 hidden test set에서 위험할 수 있다. 공개 데이터에서는 positive range bias가 강하게 나타났지만, hidden data에서도 동일한 bias 구조가 유지된다고 보장할 수 없기 때문이다. 따라서 최종 알고리즘은 OUB branch를 중심으로 사용하되, hidden distribution 변화에 대비하기 위해 symmetric robust branch를 conservative fallback으로 포함하였다. 최종 방법은 **Multi-Branch Geometry-Aware Self-Consistency Cloud Consensus with Upper-Bound Loss**, 즉 **Multi-Branch GA-SC²-UB**이다.

본 방법의 핵심은 GT-free inference이다. `main.py`는 ground truth 위치 `p`를 로드하거나 참조하지 않는다. 위치 추정 함수는 오직 각 사용자의 RTT measurement와 base station 좌표만을 입력으로 사용한다. 공개 GT는 알고리즘의 성능 평가와 measurement error 구조 분석을 위한 offline validation에만 사용되었고, 실제 inference 과정이나 bias correction 값으로 직접 사용되지 않았다.

## 2. Algorithm Explanation

제안 방법인 Multi-Branch GA-SC²-UB는 하나의 optimization 결과만 신뢰하지 않고, 여러 deterministic subset에서 생성된 localization hypothesis cloud를 이용하여 최종 위치를 결정한다. 일반적인 LS 또는 robust LS 방식은 전체 measurement를 한 번에 사용하여 하나의 위치를 추정한다. 반면 본 방법은 여러 base station subset에서 후보 위치들을 생성하고, 이 후보들이 얼마나 일관된 위치에 모이는지를 평가한다. 이를 통해 특정 measurement 또는 특정 geometry 조건에 과도하게 의존하는 문제를 완화하고자 하였다.

먼저 각 사용자에 대해 deterministic initial guess를 계산한다. 거리 측정값이 작은 base station 몇 개를 선택하고, inverse-distance weight를 적용하여 base station 좌표의 가중 평균을 초기 위치로 사용한다. 이 값은 최종 위치가 아니라 nonlinear solver의 warm start로만 사용된다.

OUB branch에서는 residual을 다음과 같이 정의한다.

$$
r_i(x)=\|x-b_i\|-d_i
$$

여기서 $x$는 추정 위치, $b_i$는 $i$번째 base station 좌표, $d_i$는 RTT measurement이다. 만약 $r_i(x)\ge0$이면 추정 위치가 측정 거리보다 더 멀다는 의미이므로 upper-bound 위반으로 보고 강하게 반영한다. 반대로 $r_i(x)<0$이면 추정 위치가 측정 거리보다 가까운 경우이므로 positive range bias 환경에서는 상대적으로 약하게 반영한다. 본 구현에서는 음의 residual에 $\sqrt{w_{neg}}$를 곱하며, $w_{neg}=10^{-3}$을 사용하였다.

Symmetric robust branch는 같은 residual을 사용하지만 one-sided 변환을 적용하지 않는다. 이 branch는 hidden data에서 one-sided positive-bias assumption이 약해질 경우를 대비한 fallback 역할을 한다. 다만 runtime과 안정성을 위해 symmetric branch를 모든 subset에서 실행하지는 않는다. 전체 base station을 사용한 symmetric solution과 final symmetric refinement만 수행하고, 최종 후보 비교에서 symmetric candidate가 GT-free score 기준으로 명확하게 더 좋을 때에만 선택한다. 점수가 비슷한 경우에는 OUB candidate를 우선한다.

Hypothesis cloud를 만들기 위해 deterministic subset library를 구성하였다. subset은 random sampling이 아니라 항상 같은 규칙으로 생성된다. 사용한 subset 구성은 다음과 같다.

| Subset type | Role |
|---|---|
| Full set | 전체 18개 base station을 이용한 기준 후보 생성 |
| Suspicious leave-one-out subset | warm-start residual이 큰 anchor를 하나씩 제거하여 특정 measurement 영향 확인 |
| Geometry-spread subset of size 6 | 각도 기준으로 넓게 퍼진 소규모 안정 후보 생성 |
| Geometry-spread subset of size 9 | subset diversity와 안정성의 균형 확보 |

각 subset에서는 OUB solve를 수행하여 위치 hypothesis를 생성한다. 이렇게 생성된 후보 위치들의 집합을 hypothesis cloud로 본다. 좋은 measurement 구조에서는 여러 subset에서 생성된 후보들이 비슷한 위치에 모인다. 반대로 특정 anchor가 불안정하거나 geometry가 나쁜 경우에는 후보들이 넓게 퍼질 수 있다. 따라서 hypothesis cloud의 분포 자체가 localization stability를 판단하는 정보가 된다.

각 hypothesis는 세 가지 기준으로 평가된다.

| Score component | Meaning | Calculation idea |
|---|---|---|
| Residual agreement $R_k$ | 전체 measurement와의 일치도 | median absolute residual + $1.4826 \times MAD$ |
| Cloud consistency $D_k$ | hypothesis cloud 중심과의 거리 | geometric median과의 Euclidean distance |
| Geometry stability $G_k$ | base station geometry 안정성 | regularized $(J^T J)^{-1}$ 기반 GDOP-like score |

세 score는 서로 scale이 다르므로 median과 MAD를 이용한 robust z-normalization을 적용한다.

$$
z(v)=\frac{v-\mathrm{median}(v)}{1.4826\cdot MAD(v)+\epsilon}
$$

최종 hypothesis score는 다음과 같이 계산한다.

$$
Q_k=z(R_k)+0.6z(D_k)+0.4z(G_k)
$$

점수가 낮은 상위 20% hypothesis를 elite set으로 선택하고, 최소 3개의 elite hypothesis를 사용한다. 최종 consensus 위치는 elite hypothesis들의 geometric median으로 계산한다. 평균을 사용하지 않고 geometric median을 사용하는 이유는 일부 hypothesis가 멀리 벗어나더라도 최종 위치가 크게 흔들리지 않도록 하기 위해서이다.

마지막 단계에서는 consensus 위치를 초기값으로 하여 전체 18개 base station을 사용하는 final refinement를 수행한다. OUB final refinement와 symmetric final refinement를 모두 계산한 뒤, 두 candidate를 GT-free score로 비교한다. 이 과정에서도 GT는 사용하지 않으며, residual agreement, cloud consistency, geometry stability만 이용한다. 최종적으로 OUB candidate와 symmetric candidate 중 더 안정적인 위치를 `p_hat`으로 반환한다.

이 알고리즘은 deterministic하며 machine learning을 사용하지 않는다. 학습된 model parameter, neural network, GT 기반 bias correction table을 사용하지 않는다. 따라서 hidden test set에서도 `d_hat`과 base station 좌표만 주어지면 동일한 규칙으로 실행될 수 있다.

## 3. Agent AI Usage

Agent AI는 최종 답을 자동으로 결정하는 용도가 아니라, 알고리즘 후보를 비교하고 구현 및 보고서 작성 과정의 오류 가능성을 줄이는 보조 도구로 사용하였다. 특히 LS, symmetric robust LS, OUB-only, subset-based consensus, GA-SC² 계열을 비교하면서 hidden test set에서의 generalization 가능성과 overfitting risk를 검토하는 데 활용하였다.

초기에는 공개 데이터에서 one-sided upper-bound loss가 매우 좋은 성능을 보였기 때문에 OUB-only 구조를 그대로 사용할 수도 있었다. 그러나 Agent AI와의 검토 과정에서 OUB-only 방식은 공개 GT 분석을 통해 확인한 positive range bias에 지나치게 의존할 수 있다는 문제가 제기되었다. Hidden data에서 bias 방향이나 bias 크기가 달라질 경우 OUB-only 방식의 성능이 저하될 수 있기 때문이다. 이 점을 반영하여 최종 구조에서는 symmetric robust branch를 conservative fallback으로 추가하였다.

Agent AI는 다음 항목에 활용되었다.

| Usage | Description |
|---|---|
| Candidate comparison | LS, robust LS, OUB-only, GA-SC² 계열의 장단점 비교 |
| Overfitting risk analysis | 공개 GT 기반 bias assumption이 hidden data에서 깨질 가능성 검토 |
| Algorithm structuring | OUB branch, symmetric fallback, hypothesis cloud, geometry score 구성 정리 |
| Implementation assistance | NumPy/SciPy 기반 deterministic solver 구조 점검 |
| Report organization | 알고리즘 설명, 결과 해석, limitation 서술 구조 정리 |

최종 판단은 공개 데이터 성능, hidden 대응성, runtime 제한, report consistency를 함께 고려하여 수행하였다. 최종 localization algorithm 자체는 AI 또는 ML 모델이 아니다. Agent AI는 개발 과정의 보조 도구로만 사용되었고, 실제 inference는 수식 기반 deterministic robust optimization으로 수행된다.

## 4. Results & Discussion

아래 표는 공개 데이터에서 `train.py`를 실행하여 얻은 offline evaluation 결과이다. GT는 `p_hat` 계산이 모두 끝난 뒤 error metric 계산에만 사용되었으며, inference 과정에는 사용되지 않았다.

| Metric | Value |
|---|---:|
| Mean error | 1.786055 m |
| Median error | 1.048367 m |
| RMSE | 3.342737 m |
| 90% error | 2.987781 m |
| 95% error | 6.416700 m |
| Max error | 35.076792 m |
| Runtime | 70.088210 s |
| `p_hat` shape | `(2, 700)` |

Mean error는 1.786055 m, median error는 1.048367 m로 나타났다. 이는 대부분의 사용자에 대해 localization error가 낮게 유지되었음을 의미한다. 또한 90% error가 2.987781 m이므로, 전체 사용자 중 상당수는 3 m 이내의 오차 범위에 들어왔다. RMSE는 3.342737 m로 mean error보다 크다. 이는 max error가 35.076792 m인 long-tail case가 남아 있기 때문이다.

OUB branch는 공개 데이터에서 강한 positive range bias 구조를 잘 반영하여 높은 성능을 보였다. 그러나 본 방법은 OUB-only로 끝내지 않고 symmetric robust fallback을 포함하였다. 이 선택은 공개 데이터 성능을 조금 더 공격적으로 최적화하기보다, hidden test set에서 bias structure가 달라질 가능성을 고려한 것이다. 따라서 최종 구조는 public data 성능과 hidden robustness 사이의 균형을 목표로 한다.

Hypothesis cloud를 사용하는 이유는 특정 measurement 하나에 의해 결과가 크게 흔들리는 것을 줄이기 위해서이다. 여러 subset에서 비슷한 위치 후보가 반복적으로 생성된다면 해당 위치는 measurement 조합 변화에 대해 안정적이라고 볼 수 있다. 반대로 특정 subset에서만 좋은 residual을 보이는 위치는 cloud consistency나 geometry stability에서 낮은 평가를 받을 수 있다.

Runtime은 공개 700명 기준 약 70.1초로 측정되었다. Hidden test set은 사용자 수가 300명으로 알려져 있으므로, 동일한 실행 환경에서 10분 제한을 만족할 가능성이 높다. 또한 모든 subset에서 symmetric branch를 실행하지 않고 OUB-dominant 구조를 사용했기 때문에, multi-branch fallback을 포함하면서도 runtime을 제어할 수 있었다.

한계도 존재한다. 첫째, 공개 데이터에서 관찰된 positive range bias가 hidden data에서도 동일하게 유지된다고 보장할 수 없다. 이를 완화하기 위해 symmetric fallback을 포함했지만, hidden distribution이 크게 다르면 성능 저하가 발생할 수 있다. 둘째, 극단적인 NLOS outlier나 geometry가 불리한 위치에서는 long-tail error가 남을 수 있다. 셋째, runtime을 고려해 subset 수와 solver iteration을 제한했기 때문에, 더 많은 subset을 사용하는 방식보다 일부 어려운 case에서 hypothesis diversity가 부족할 수 있다.

그럼에도 불구하고 본 방법은 GT-free inference, deterministic execution, hidden compatibility, runtime safety를 동시에 만족하도록 설계되었다. 또한 단순 LS나 일반 robust LS와 달리 measurement-level weighting이 아니라 hypothesis-level self-consistency를 활용한다는 점에서 차별성을 가진다.

## 5. Reference

본 프로젝트에서는 기존 방법을 그대로 복사하지 않고, localization 문제에 필요한 개념들을 참고한 뒤 본 과제의 RTT dataset과 hidden test 조건에 맞게 재구성하였다. 특히 참고한 개념과 본인이 구현한 부분을 명확히 구분하기 위해 아래와 같이 정리하였다.

### 5.1 SciPy `least_squares` documentation

SciPy `least_squares` documentation에서는 nonlinear least squares solver의 사용 방식, bound constraint, analytic Jacobian 입력 방식, `soft_l1` robust loss, `max_nfev`를 통한 반복 횟수 제한 방식을 참고하였다.

다만 SciPy는 solver API만 제공한다. 본 프로젝트의 OUB residual, deterministic subset library, hypothesis cloud scoring, geometric median consensus, conservative symmetric fallback 구조는 본 과제 조건에 맞게 직접 설계하였다. 즉, SciPy는 최적화 도구로 사용되었고, 위치 추정 알고리즘 자체는 본 프로젝트에서 구성하였다.

### 5.2 Median Absolute Deviation and robust scale estimation

Median Absolute Deviation은 outlier에 민감한 mean/std 대신 median과 MAD를 이용하여 residual scale을 안정적으로 추정하는 개념으로 참고하였다. 본 프로젝트에서는 `1.4826 * MAD`를 robust scale estimate로 사용하였다.

본 방법에서는 MAD를 단순히 outlier threshold를 정하는 용도로만 사용하지 않았다. Residual agreement, cloud consistency, geometry stability score의 scale을 맞추기 위한 robust z-normalization에 사용하였다. 이를 통해 특정 score 항목 하나가 지나치게 커져 최종 hypothesis selection을 지배하는 문제를 줄이고자 하였다.

### 5.3 Geometric median and Weiszfeld-style iteration

Geometric median은 여러 점의 평균보다 outlier에 덜 민감한 robust center를 찾는 방법으로 참고하였다. 일반적인 평균은 일부 hypothesis가 멀리 벗어날 경우 중심이 크게 흔들릴 수 있으므로, 본 프로젝트에서는 geometric median을 사용하였다.

본 프로젝트에서 직접 적용한 부분은 localization hypothesis cloud의 중심 계산과 elite hypothesis consensus이다. 여러 subset에서 생성된 위치 후보들 중 안정적으로 모이는 위치를 선택하기 위해 전체 hypothesis cloud의 geometric median을 계산하고, 이후 score가 좋은 elite hypothesis들에 대해 다시 geometric median을 계산하였다.

### 5.4 GDOP / DOP concept in localization

GDOP 또는 DOP 개념은 base station 또는 satellite geometry가 positioning accuracy에 영향을 준다는 점을 참고하였다. 같은 measurement error가 있더라도 anchor 배치가 좋지 않으면 위치 오차가 더 크게 증폭될 수 있다.

본 프로젝트에서는 기존 GDOP 공식을 그대로 사용하는 대신, 각 hypothesis 위치에서 base station 방향 vector로 Jacobian을 구성하고, regularized inverse 기반의 geometry stability score를 설계하였다. 이 score는 residual만 작은 후보가 아니라, 기하적으로도 안정적인 후보를 선택하기 위해 사용하였다.

### 5.5 RTT/NLOS localization background

RTT measurement는 NLOS, multipath, propagation delay에 의해 실제 거리보다 크게 관측될 수 있다는 localization 문제 배경을 참고하였다. 이 점은 one-sided upper-bound loss를 고려하게 된 주요 동기이다.

하지만 본 프로젝트에서는 별도의 NLOS classification model이나 학습 기반 bias correction을 사용하지 않았다. Public data에서 관찰한 positive range bias 가능성을 바탕으로 OUB branch를 설계하되, hidden data에서 bias assumption이 달라질 위험을 줄이기 위해 symmetric robust fallback을 추가하였다. 따라서 최종 방법은 public GT에 직접 맞춘 bias correction이 아니라, GT-free score 기반의 multi-branch consensus 방식이다.

### 5.6 Project README and evaluation rule

Project README에서는 제출 파일 구성, `DH_FR1.mat` 파일명, `main()` 함수 정의, `p_hat` shape `(2, num_user)`, `num_user = d_hat.shape[1]`, 10분 실행 제한, GT-free inference 조건을 참고하였다.

본 구현에서는 이 규칙을 만족하도록 `main.py`가 `p`를 로드하지 않고 `d_hat`과 base station 좌표만으로 `p_hat`을 반환하게 하였다. `train.py`에서는 `main.py`와 동일한 localization algorithm을 포함하였고, GT `p`는 `p_hat` 계산이 끝난 뒤 offline evaluation metric 계산에만 사용하였다.

정리하면, 본 프로젝트에서 참고한 기존 개념들은 robust optimization, robust scale estimation, robust consensus, geometry-aware localization에 관한 기본 아이디어를 제공하였다. 그러나 최종 알고리즘은 단순히 기존 방법 하나를 적용한 것이 아니라, OUB-dominant branch, deterministic subset hypothesis cloud, residual agreement, cloud consistency, geometry stability, geometric median consensus, conservative symmetric fallback을 결합하여 본 과제의 hidden test 조건에 맞게 구성한 것이다.
