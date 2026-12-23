# 확률 및 통계 2주차 — 이산·연속 분포, 기댓값, 분산

> 📅 2026-12-23 · 기초 역량 학습 (IC & SRI Lab)
> 지난주: 확률 기본, 조건부 확률, 베이즈 정리
> 다음 주: 정규분포, 중심극한정리

---

## 1. 확률변수 (Random Variable)

### 1.1 정의
- 표본공간의 각 결과에 **숫자를 대응시키는 함수** $`X : S \to \mathbb{R}`$
- 대문자 $`X`$ = 확률변수, 소문자 $`x`$ = 그 변수가 실제로 가지는 값
- 예) 동전 2개를 던져서 나온 앞면의 개수 $`X`$
  - $`S = \{HH, HT, TH, TT\}`$ → $`X(HH)=2,\ X(HT)=X(TH)=1,\ X(TT)=0`$

### 1.2 이산 vs 연속
| | 이산 확률변수 (discrete) | 연속 확률변수 (continuous) |
|---|---|---|
| 가질 수 있는 값 | 셀 수 있음 (0, 1, 2, …) | 구간 안의 모든 실수 |
| 예 | 주사위 눈, 불량품 개수, 방문자 수 | 키, 시간, 온도 |
| 확률 표현 | **확률질량함수 (PMF)** $`p(x)`$ | **확률밀도함수 (PDF)** $`f(x)`$ |
| 확률 계산 | **합** $`\sum`$ | **적분** $`\int`$ |
| $`P(X = a)`$ | 0보다 클 수 있음 | **항상 0** |

---

## 2. 이산 확률분포

### 2.1 확률질량함수 (PMF)
```math
p(x) = P(X = x)
```
조건:
1. $`p(x) \ge 0`$
2. $`\sum_x p(x) = 1`$

- 예) 동전 2개, 앞면 개수 $`X`$

| $`x`$ | 0 | 1 | 2 |
|---|---|---|---|
| $`p(x)`$ | 1/4 | 2/4 | 1/4 |

### 2.2 누적분포함수 (CDF)
```math
F(x) = P(X \le x) = \sum_{t \le x} p(t)
```
- 계단 모양으로 증가함 (값이 있는 곳에서만 뜀)
- 위 예: $`F(0)=1/4,\ F(1)=3/4,\ F(2)=1`$

---

## 3. 연속 확률분포

### 3.1 확률밀도함수 (PDF)
```math
P(a \le X \le b) = \int_a^b f(x)\,dx
```
조건:
1. $`f(x) \ge 0`$
2. $`\int_{-\infty}^{\infty} f(x)\,dx = 1`$

- **확률 = 넓이**. $`f(x)`$ 자체는 확률이 아니라서 **1보다 클 수도 있음**
- 한 점의 넓이는 0이라서 $`P(X = a) = 0`$
  → $`P(a \le X \le b) = P(a < X < b)`$ (등호가 있든 없든 같음, 이산과의 큰 차이!)

### 3.2 누적분포함수 (CDF)
```math
F(x) = P(X \le x) = \int_{-\infty}^{x} f(t)\,dt, \qquad f(x) = F'(x)
```
- 매끄럽게 증가하는 곡선
- $`P(a \le X \le b) = F(b) - F(a)`$

### 3.3 예제
$`f(x) = 2x\ (0 \le x \le 1)`$, 나머지 구간은 0
- 확인: $`\int_0^1 2x\,dx = [x^2]_0^1 = 1`$ ✅
- $`P(X \le 0.5) = \int_0^{0.5} 2x\,dx = 0.25`$
- CDF: $`F(x) = x^2\ (0 \le x \le 1)`$

---

## 4. 기댓값 (Expected Value)

### 4.1 정의
확률변수의 **평균**. 확률을 가중치로 한 가중평균 (분포의 "무게중심")
```math
E[X] = \mu = \sum_x x\,p(x) \quad(\text{이산}), \qquad E[X] = \int_{-\infty}^{\infty} x\,f(x)\,dx \quad(\text{연속})
```

- 주사위: $`E[X] = (1+2+3+4+5+6)\cdot\frac{1}{6} = 3.5`$
  → 실제로 3.5가 나올 수는 없지만, 여러 번 던져서 평균을 내면 3.5에 가까워진다는 뜻
- 위 연속 예제: $`E[X] = \int_0^1 x \cdot 2x\,dx = \frac{2}{3}`$

### 4.2 함수의 기댓값
```math
E[g(X)] = \sum_x g(x)\,p(x) \quad\text{또는}\quad \int g(x)\,f(x)\,dx
```
- 예) $`E[X^2] = \sum_x x^2\,p(x)`$ → 분산 계산에 사용

### 4.3 성질 (선형성)
```math
E[aX + b] = aE[X] + b, \qquad E[X + Y] = E[X] + E[Y]
```
- $`E[X+Y] = E[X]+E[Y]`$ 는 $`X, Y`$ 가 **독립이 아니어도** 항상 성립
- $`E[XY] = E[X]E[Y]`$ 는 **독립일 때만** 성립
- ⚠️ 일반적으로 $`E[g(X)] \ne g(E[X])`$ (예: $`E[X^2] \ne (E[X])^2`$)

---

## 5. 분산과 표준편차 (Variance & Standard Deviation)

### 5.1 정의
평균에서 **얼마나 퍼져 있는지**: 편차 제곱의 기댓값
```math
\mathrm{Var}(X) = \sigma^2 = E\big[(X - \mu)^2\big]
```
**계산용 공식** (훨씬 자주 씀):
```math
\mathrm{Var}(X) = E[X^2] - (E[X])^2
```
"제곱의 평균 − 평균의 제곱"

- **표준편차** $`\sigma = \sqrt{\mathrm{Var}(X)}`$ → 원래 데이터와 단위가 같음

### 5.2 예제
- 주사위: $`E[X^2] = \frac{1+4+9+16+25+36}{6} = \frac{91}{6}`$
```math
\mathrm{Var}(X) = \frac{91}{6} - 3.5^2 = \frac{35}{12} \approx 2.92, \qquad \sigma \approx 1.71
```
- 연속 예제 $`f(x)=2x`$: $`E[X^2] = \int_0^1 x^2 \cdot 2x\,dx = \frac{1}{2}`$
```math
\mathrm{Var}(X) = \frac{1}{2} - \left(\frac{2}{3}\right)^2 = \frac{1}{18}
```

### 5.3 성질
```math
\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)
```
- $`b`$ (평행이동)는 퍼짐에 영향 없음 → 사라짐
- $`a`$ 는 **제곱**으로 나옴 (부호 상관없이 $`\mathrm{Var}(-X) = \mathrm{Var}(X)`$)
- $`X, Y`$ 가 **독립**이면 $`\mathrm{Var}(X \pm Y) = \mathrm{Var}(X) + \mathrm{Var}(Y)`$
  ⚠️ 빼기여도 분산은 **더해짐**!
- $`\mathrm{Var}(X) \ge 0`$, 상수의 분산은 0

---

## 6. 대표적인 분포

### 6.1 이산 분포
| 분포 | 상황 | PMF | $`E[X]`$ | $`\mathrm{Var}(X)`$ |
|---|---|---|---|---|
| 베르누이 $`\mathrm{Bern}(p)`$ | 성공(1)/실패(0) 한 번 | $`p^x(1-p)^{1-x}`$ | $`p`$ | $`p(1-p)`$ |
| 이항 $`B(n,p)`$ | $`n`$ 번 중 성공 횟수 | $`\binom{n}{x}p^x(1-p)^{n-x}`$ | $`np`$ | $`np(1-p)`$ |
| 포아송 $`\mathrm{Pois}(\lambda)`$ | 단위 시간·공간당 사건 수 | $`\frac{e^{-\lambda}\lambda^x}{x!}`$ | $`\lambda`$ | $`\lambda`$ |
| 기하 $`\mathrm{Geo}(p)`$ | 첫 성공까지 시행 횟수 | $`(1-p)^{x-1}p`$ | $`\frac{1}{p}`$ | $`\frac{1-p}{p^2}`$ |

- **이항분포 = 독립인 베르누이 $`n`$ 개의 합** → 평균·분산도 $`n`$ 배 ($`np`$, $`np(1-p)`$)
- **포아송**: 평균 = 분산 = $`\lambda`$. $`n`$ 이 크고 $`p`$ 가 작으면 $`B(n,p) \approx \mathrm{Pois}(np)`$

### 6.2 연속 분포
| 분포 | 상황 | PDF | $`E[X]`$ | $`\mathrm{Var}(X)`$ |
|---|---|---|---|---|
| 균등 $`U(a,b)`$ | 구간 안에서 모두 똑같이 | $`\frac{1}{b-a}`$ | $`\frac{a+b}{2}`$ | $`\frac{(b-a)^2}{12}`$ |
| 지수 $`\mathrm{Exp}(\lambda)`$ | 다음 사건까지 기다리는 시간 | $`\lambda e^{-\lambda x}\ (x\ge0)`$ | $`\frac{1}{\lambda}`$ | $`\frac{1}{\lambda^2}`$ |
| 정규 $`N(\mu,\sigma^2)`$ | 종 모양, 자연 현상 | $`\frac{1}{\sqrt{2\pi}\sigma}e^{-\frac{(x-\mu)^2}{2\sigma^2}}`$ | $`\mu`$ | $`\sigma^2`$ |

- 정규분포는 **3주차**에서 자세히 (표준화, 중심극한정리)
- 지수분포는 **무기억성**: $`P(X > s+t \mid X > s) = P(X > t)`$ (이미 기다린 시간은 상관없음)

---

## 7. 딥러닝과의 연결
- **분류 출력**: softmax는 클래스에 대한 **이산 분포(PMF)**. 이진 분류의 sigmoid 출력은 베르누이의 $`p`$
- **손실 함수 = 기댓값**: 학습은 $`E_{(x,y)\sim\text{data}}[\mathcal{L}]`$ 를 최소화하는 것이고, 미니배치 평균은 그 기댓값의 추정치
- **가중치 초기화**: Xavier/He 초기화는 층을 지나도 **분산**이 유지되도록 설계함
- **정규화**: BatchNorm은 각 특징을 평균 0, 분산 1로 맞춤 → $`\frac{x - \mu}{\sigma}`$ (3주차 표준화와 같은 아이디어)

---

## 8. Python으로 확인하기

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

# 1) 주사위: 기댓값 3.5, 분산 35/12
x = np.arange(1, 7)
p = np.full(6, 1/6)
E = (x * p).sum()
Var = (x**2 * p).sum() - E**2
print(E, Var)                               # 3.5, 2.9167

rolls = rng.integers(1, 7, 1_000_000)
print(rolls.mean(), rolls.var())            # 약 3.5, 약 2.92

# 2) 이항분포 B(10, 0.3): 평균 np = 3, 분산 np(1-p) = 2.1
b = stats.binom(n=10, p=0.3)
print(b.mean(), b.var(), b.pmf(3))          # 3.0, 2.1, P(X=3)=0.2668

# 3) 포아송 λ=2: 평균 = 분산 = 2
po = stats.poisson(mu=2)
print(po.mean(), po.var(), po.pmf(0))       # 2.0, 2.0, 0.1353

# 4) 연속: f(x) = 2x on [0,1] → 역변환 샘플링 (F(x)=x^2 이므로 X = sqrt(U))
s = np.sqrt(rng.random(1_000_000))
print(s.mean(), s.var())                    # 약 0.667, 약 0.0556 (=1/18)

# 5) Var(aX+b) = a^2 Var(X)
print(np.var(3 * rolls + 5), 9 * rolls.var())   # 거의 같음
```

---

## 9. 한 줄 요약
- **이산** = PMF, 합으로 계산. **연속** = PDF, 적분(넓이)으로 계산, $`P(X=a)=0`$.
- **CDF** $`F(x) = P(X \le x)`$, 연속이면 $`f = F'`$.
- **기댓값**: 확률 가중평균. $`E[aX+b] = aE[X]+b`$, 합의 기댓값 = 기댓값의 합.
- **분산**: $`E[X^2] - (E[X])^2`$. $`\mathrm{Var}(aX+b) = a^2\mathrm{Var}(X)`$, 독립이면 $`\mathrm{Var}(X\pm Y) = \mathrm{Var}(X)+\mathrm{Var}(Y)`$.
- **외울 것**: 이항 $`np,\ np(1-p)`$ / 포아송 $`\lambda,\ \lambda`$ / 균등 $`\frac{a+b}{2},\ \frac{(b-a)^2}{12}`$ / 지수 $`\frac{1}{\lambda},\ \frac{1}{\lambda^2}`$

## 10. 스스로 확인 문제
1. $`P(X=k) = ck\ (k=1,2,3,4)`$ 일 때 $`c`$ 와 $`E[X]`$ 는?
2. $`f(x) = cx^2\ (0 \le x \le 3)`$ 가 PDF일 때 $`c`$ 와 $`P(X \le 1)`$ 은?
3. $`X \sim B(10, 0.3)`$ 의 평균과 분산은?
4. $`E[X]=2,\ \mathrm{Var}(X)=3`$ 일 때 $`E[2X+1]`$, $`\mathrm{Var}(2X+1)`$, $`E[X^2]`$ 은?
5. 한 시간에 평균 2통의 전화가 오는 포아송 분포에서, 한 시간 동안 전화가 한 통도 안 올 확률은?
6. 독립인 $`X, Y`$ 에서 $`\mathrm{Var}(X)=4,\ \mathrm{Var}(Y)=1`$ 일 때 $`\mathrm{Var}(X - Y)`$ 는?

<details>
<summary>정답</summary>

1. $`c(1+2+3+4) = 1 \Rightarrow c = \frac{1}{10}`$, $`E[X] = \frac{1\cdot1 + 2\cdot2 + 3\cdot3 + 4\cdot4}{10} = 3`$
2. $`c \cdot \frac{3^3}{3} = 9c = 1 \Rightarrow c = \frac{1}{9}`$, $`P(X\le1) = \int_0^1 \frac{x^2}{9}dx = \frac{1}{27}`$
3. 평균 $`np = 3`$, 분산 $`np(1-p) = 2.1`$
4. $`E[2X+1] = 5`$, $`\mathrm{Var}(2X+1) = 4 \times 3 = 12`$, $`E[X^2] = \mathrm{Var}(X) + (E[X])^2 = 3 + 4 = 7`$
5. $`P(X=0) = e^{-2} \approx 0.135`$
6. $`4 + 1 = 5`$ (빼기여도 분산은 더한다)

</details>
