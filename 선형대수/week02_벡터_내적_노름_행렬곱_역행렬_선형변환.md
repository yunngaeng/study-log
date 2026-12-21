# 선형대수 2주차 — 벡터, 내적, 노름, 행렬 곱, 역행렬, 선형 변환

> 📅 2026-12-22 (화) 수업분 · 기초 역량 학습 (IC & SRI Lab)
> 1주차(12/15)는 NVIDIA 특강으로 대체 · 다음 주: 고유값과 고유벡터

---

## 1. 벡터 (Vector)

### 1.1 정의
- **스칼라(scalar)**: 크기만 있는 값. 예) `3`, `-1.5`
- **벡터(vector)**: 크기와 방향을 가진 값. 숫자를 순서대로 나열한 것.

```math
\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix} \in \mathbb{R}^n
```

- 기본은 **열벡터(column vector)**, 가로로 쓰면 전치 $`\mathbf{v}^T = [v_1, v_2, \dots, v_n]`$
- 기하학적 의미: 원점에서 점 $`(v_1, \dots, v_n)`$ 을 가리키는 화살표
- 딥러닝 관점: 이미지 한 장(32×32×3)을 펼치면 3072차원 벡터 하나 → CS231n의 kNN/선형분류기가 다루는 입력

### 1.2 기본 연산
| 연산 | 식 | 의미 |
|---|---|---|
| 덧셈 | $`\mathbf{u}+\mathbf{v} = [u_1+v_1, \dots, u_n+v_n]^T`$ | 화살표 이어 붙이기 (평행사변형 법칙) |
| 스칼라배 | $`c\mathbf{v} = [cv_1, \dots, cv_n]^T`$ | 길이를 $`\|c\|`$배, $`c<0`$이면 방향 반대 |
| 뺄셈 | $`\mathbf{u}-\mathbf{v} = \mathbf{u}+(-1)\mathbf{v}`$ | $`\mathbf{v}`$ 끝에서 $`\mathbf{u}`$ 끝으로 가는 벡터 |

### 1.3 선형결합 (Linear Combination)
```math
c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k
```
- 벡터들에 스칼라를 곱해서 더한 것. 선형대수 전체의 출발점.
- 예) $`\mathbf{e}_1=[1,0]^T,\ \mathbf{e}_2=[0,1]^T`$ 의 선형결합으로 $`\mathbb{R}^2`$ 의 모든 벡터를 만들 수 있음 → **표준기저(standard basis)**

---

## 2. 내적 (Dot Product / Inner Product)

### 2.1 대수적 정의
```math
\mathbf{u}\cdot\mathbf{v} = \mathbf{u}^T\mathbf{v} = \sum_{i=1}^{n} u_i v_i = u_1v_1 + u_2v_2 + \cdots + u_nv_n
```
- 결과는 **스칼라** (벡터 아님!)
- 예) $`[1,2,3]\cdot[4,-5,6] = 4 - 10 + 18 = 12`$

### 2.2 기하학적 정의
```math
\mathbf{u}\cdot\mathbf{v} = \|\mathbf{u}\|\,\|\mathbf{v}\|\cos\theta
```
- $`\theta`$ : 두 벡터 사이의 각
- 부호로 방향 관계를 알 수 있음

| 내적 값 | 각도 | 의미 |
|---|---|---|
| $`> 0`$ | $`0^\circ \le \theta < 90^\circ`$ | 비슷한 방향 |
| $`= 0`$ | $`\theta = 90^\circ`$ | **직교(orthogonal)** |
| $`< 0`$ | $`90^\circ < \theta \le 180^\circ`$ | 반대 방향 |

### 2.3 성질
- 교환법칙: $`\mathbf{u}\cdot\mathbf{v} = \mathbf{v}\cdot\mathbf{u}`$
- 분배법칙: $`\mathbf{u}\cdot(\mathbf{v}+\mathbf{w}) = \mathbf{u}\cdot\mathbf{v} + \mathbf{u}\cdot\mathbf{w}`$
- 스칼라: $`(c\mathbf{u})\cdot\mathbf{v} = c(\mathbf{u}\cdot\mathbf{v})`$
- 자기 자신과의 내적: $`\mathbf{v}\cdot\mathbf{v} = \|\mathbf{v}\|^2 \ge 0`$ (0일 필요충분조건은 $`\mathbf{v}=\mathbf{0}`$)

### 2.4 정사영 (Projection)
$`\mathbf{u}`$ 를 $`\mathbf{v}`$ 방향으로 내린 그림자:
```math
\text{proj}_{\mathbf{v}}\mathbf{u} = \frac{\mathbf{u}\cdot\mathbf{v}}{\mathbf{v}\cdot\mathbf{v}}\,\mathbf{v}
```
→ 나중에 최소제곱법(5주차), PCA(4주차)에서 다시 나옴

### 2.5 코사인 유사도 (Cosine Similarity)
```math
\cos\theta = \frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|} \in [-1, 1]
```
- 크기는 무시하고 **방향만** 비교 → 임베딩/검색/추천에서 자주 쓰임
- 선형분류기의 점수 $`s = W\mathbf{x} + b`$ 도 결국 "각 클래스 템플릿 $`\mathbf{w}_k`$ 와 입력 $`\mathbf{x}`$ 의 내적"

### 2.6 추가 정리: 결과가 숫자인지 벡터인지
내적은 성분끼리 **곱한 뒤 모두 더해서** 숫자 하나가 된다.

| 연산 | 결과 |
|---|---|
| $`\mathbf{u}+\mathbf{v}`$, $`\mathbf{u}-\mathbf{v}`$ | 벡터 |
| $`\mathbf{u}\cdot\mathbf{v}`$ | **숫자** |
| 코사인 유사도 $`\cos\theta`$ | **숫자** (각도 정보) |
| 정사영 $`\text{proj}_{\mathbf{v}}\mathbf{u}`$ | **벡터** ($`\mathbf{v}`$ 방향 성분) |

**자주 쓰는 cos 값**

| $`\theta`$ | 0° | 30° | 45° | 60° | 90° | 120° | 180° |
|---|---|---|---|---|---|---|---|
| $`\cos\theta`$ | $`1`$ | $`\sqrt{3}/2`$ | $`\sqrt{2}/2`$ | $`1/2`$ | $`0`$ | $`-1/2`$ | $`-1`$ |

---

## 3. 노름 (Norm)

### 3.1 정의
벡터의 "크기(길이)"를 재는 함수 $`\|\cdot\|`$. 다음 세 조건을 만족해야 함:
1. $`\|\mathbf{v}\| \ge 0`$, 그리고 $`\|\mathbf{v}\| = 0 \iff \mathbf{v} = \mathbf{0}`$
2. $`\|c\mathbf{v}\| = |c|\,\|\mathbf{v}\|`$
3. **삼각부등식** $`\|\mathbf{u}+\mathbf{v}\| \le \|\mathbf{u}\| + \|\mathbf{v}\|`$

### 3.2 $`L_p`$ 노름
```math
\|\mathbf{v}\|_p = \left(\sum_{i=1}^n |v_i|^p\right)^{1/p}
```

| 이름 | 식 | 별칭 / 쓰임 |
|---|---|---|
| $`L_1`$ | $`\sum \|v_i\|`$ | 맨해튼 거리, L1 정규화(Lasso) → 희소(sparse)한 해 |
| $`L_2`$ | $`\sqrt{\sum v_i^2} = \sqrt{\mathbf{v}\cdot\mathbf{v}}`$ | 유클리드 거리, L2 정규화(weight decay) |
| $`L_\infty`$ | $`\max_i \|v_i\|`$ | 최대 노름, 적대적 공격(adversarial)의 섭동 크기 |

- 예) $`\mathbf{v} = [3, -4]`$ → $`\|\mathbf{v}\|_1 = 7`$, $`\|\mathbf{v}\|_2 = 5`$, $`\|\mathbf{v}\|_\infty = 4`$
- 단위 원 모양: $`L_1`$ 은 마름모, $`L_2`$ 는 원, $`L_\infty`$ 는 정사각형

### 3.3 거리 (Distance)
```math
d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|
```
- CS231n 1주차 kNN에서 이미지 간 거리를 $`L_1`$ 또는 $`L_2`$ 로 계산함 → 바로 이 개념!

### 3.4 단위벡터와 정규화
```math
\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|}, \qquad \|\hat{\mathbf{v}}\| = 1
```
- 방향만 남기고 크기를 1로 맞춤

### 3.5 꼭 알아야 할 부등식
- **코시-슈바르츠 부등식**: $`|\mathbf{u}\cdot\mathbf{v}| \le \|\mathbf{u}\|\,\|\mathbf{v}\|`$
  → 이 덕분에 $`\cos\theta`$ 가 항상 $`[-1,1]`$ 안에 들어감
- **삼각부등식**: $`\|\mathbf{u}+\mathbf{v}\| \le \|\mathbf{u}\| + \|\mathbf{v}\|`$

### 3.6 추가 정리: 계산할 때 주의할 점
- $`\|c\mathbf{v}\| = |c|\,\|\mathbf{v}\|`$ 에서 $`c`$ 가 음수여도 길이는 양수이므로 **절댓값**을 붙인다.
- 거리 $`\|\mathbf{u}-\mathbf{v}\|_2`$ 는 **모든 성분**의 차를 제곱해서 더한 뒤 루트를 씌운다.
- $`L_1`$ 은 절댓값의 **합**, $`L_2`$ 는 제곱합의 **루트**, $`L_\infty`$ 는 절댓값 중 **최댓값**.

---

## 4. 행렬 곱 (Matrix Multiplication)

### 4.1 정의
$`A \in \mathbb{R}^{m\times n}`$, $`B \in \mathbb{R}^{n\times p}`$ 이면 $`AB \in \mathbb{R}^{m\times p}`$ 이고
```math
(AB)_{ij} = \sum_{k=1}^{n} a_{ik}\,b_{kj} = (A\text{의 } i\text{번째 행}) \cdot (B\text{의 } j\text{번째 열})
```
- **앞 행렬의 열 수 = 뒤 행렬의 행 수** 여야 곱할 수 있음: $`(m\times n)(n\times p) \to (m\times p)`$
- 즉 행렬 곱의 각 원소는 **내적** 하나!
- 예)
```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}
\begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}
=
\begin{bmatrix} 1\cdot5+2\cdot7 & 1\cdot6+2\cdot8 \\ 3\cdot5+4\cdot7 & 3\cdot6+4\cdot8 \end{bmatrix}
=
\begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
```

### 4.2 행렬-벡터 곱의 두 가지 해석
```math
A\mathbf{x} = \begin{bmatrix} \mathbf{r}_1 \cdot \mathbf{x} \\ \vdots \\ \mathbf{r}_m \cdot \mathbf{x} \end{bmatrix}
\quad\text{(행 관점: 내적 m개)}
\qquad
A\mathbf{x} = x_1\mathbf{a}_1 + x_2\mathbf{a}_2 + \cdots + x_n\mathbf{a}_n
\quad\text{(열 관점: 열벡터의 선형결합)}
```
- 열 관점이 중요: $`A\mathbf{x} = \mathbf{b}`$ 를 푼다 = $`\mathbf{b}`$ 를 $`A`$ 의 열들의 선형결합으로 만들 수 있는가?
- 연립방정식 전체를 $`A\mathbf{x} = \mathbf{b}`$ 한 줄로 쓸 수 있음

### 4.3 성질
| 성립 ✅ | 성립 안 함 ❌ |
|---|---|
| 결합법칙 $`(AB)C = A(BC)`$ | **교환법칙** $`AB \ne BA`$ (일반적으로) |
| 분배법칙 $`A(B+C) = AB + AC`$ | $`AB = 0`$ 이어도 $`A=0`$ 또는 $`B=0`$ 이라는 보장 없음 |
| 항등원 $`AI = IA = A`$ | $`AB = AC`$ 라도 $`B = C`$ 라는 보장 없음 |

### 4.4 전치 (Transpose)
- $`(A^T)_{ij} = a_{ji}`$ : 행과 열을 뒤바꿈
- $`(A^T)^T = A`$, $`(A+B)^T = A^T + B^T`$, $`(AB)^T = B^T A^T`$ (**순서가 뒤집힘!**)
- 내적도 행렬 곱: $`\mathbf{u}\cdot\mathbf{v} = \mathbf{u}^T\mathbf{v}`$ (1×n 곱하기 n×1 = 1×1)
- 대칭행렬: $`A^T = A`$. $`A^TA`$ 는 항상 대칭

### 4.5 추가 정리: 열을 세로로 세워서 계산하기
```math
\begin{bmatrix} a & b \\ c & d \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix}
= x\begin{bmatrix} a \\ c \end{bmatrix} + y\begin{bmatrix} b \\ d \end{bmatrix}
```
- $`A`$ 의 **열**을 세로로 세우고 $`\mathbf{x}`$ 의 성분을 곱해서 더한다. 이 관점이 6.2의 "행렬의 열 = 기저벡터가 가는 곳"으로 이어진다.
- $`\mathbf{u}^T\mathbf{v}`$ 는 **숫자**(내적), $`\mathbf{u}\mathbf{v}^T`$ 는 **행렬**(외적, outer product).

---

## 5. 역행렬 (Inverse Matrix)

### 5.1 정의
정사각행렬 $`A \in \mathbb{R}^{n\times n}`$ 에 대해
```math
AA^{-1} = A^{-1}A = I
```
를 만족하는 $`A^{-1}`$ 가 있으면 $`A`$ 는 **가역(invertible) / 정칙(nonsingular)**, 없으면 **특이(singular)**

### 5.2 2×2 역행렬 공식
```math
A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}
\quad\Rightarrow\quad
A^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
```
- $`ad - bc = \det(A)`$. **0이면 역행렬이 없음**
- 예) $`A = \begin{bmatrix} 4 & 7 \\ 2 & 6 \end{bmatrix}`$, $`\det A = 24 - 14 = 10`$ → $`A^{-1} = \frac{1}{10}\begin{bmatrix} 6 & -7 \\ -2 & 4 \end{bmatrix}`$

### 5.3 일반적인 구하는 법: 가우스-조던 소거
```math
[\,A \mid I\,] \xrightarrow{\text{행 기본 연산 (RREF)}} [\,I \mid A^{-1}\,]
```
- 왼쪽이 $`I`$ 가 안 되면(영행이 생기면) 역행렬 없음

### 5.4 성질
- $`(A^{-1})^{-1} = A`$
- $`(AB)^{-1} = B^{-1}A^{-1}`$ (전치처럼 **순서가 뒤집힘**)
- $`(A^T)^{-1} = (A^{-1})^T`$
- $`\det(A^{-1}) = 1/\det(A)`$

### 5.5 가역행렬 정리 (서로 동치)
$`n\times n`$ 행렬 $`A`$ 에 대해 다음은 모두 같은 말:
1. $`A^{-1}`$ 가 존재한다
2. $`\det(A) \ne 0`$
3. $`A\mathbf{x} = \mathbf{b}`$ 가 유일한 해 $`\mathbf{x} = A^{-1}\mathbf{b}`$ 를 가진다
4. $`A\mathbf{x} = \mathbf{0}`$ 의 해는 $`\mathbf{x} = \mathbf{0}`$ 뿐이다
5. RREF가 $`I`$, rank $`= n`$, 자유변수 0개
6. $`A`$ 의 열벡터들이 일차독립

> 💡 실제 계산에서는 $`A^{-1}`$ 을 직접 구하기보다 `np.linalg.solve(A, b)` 로 푸는 게 더 빠르고 수치적으로 안정적

### 5.6 추가 정리: 행렬식(det)의 성질
- $`\det(A^T) = \det(A)`$
- $`\det(AB) = \det(A)\det(B)`$ → $`\det(A^2) = \det(A)^2`$
- $`\det(cA) = c^n\det(A)`$ ($`n\times n`$ 행렬). $`n`$ 개의 행 모두에 $`c`$ 가 곱해지기 때문이고, **2×2에서는 $`c^2`$ 배**가 된다.

---

## 6. 선형 변환 (Linear Transformation)

### 6.1 정의
함수 $`T: \mathbb{R}^n \to \mathbb{R}^m`$ 이 다음 두 조건을 만족하면 **선형 변환**:
```math
T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v}), \qquad T(c\mathbf{v}) = c\,T(\mathbf{v})
```
- 한 줄로: $`T(c\mathbf{u} + d\mathbf{v}) = cT(\mathbf{u}) + dT(\mathbf{v})`$ → **선형결합을 보존**
- 당연한 결과: $`T(\mathbf{0}) = \mathbf{0}`$ (원점은 원점으로). 그래서 평행이동 $`T(\mathbf{x}) = \mathbf{x} + \mathbf{b}`$ 는 선형 변환이 **아님**

### 6.2 선형 변환 = 행렬 곱
모든 선형 변환은 행렬 곱 $`T(\mathbf{x}) = A\mathbf{x}`$ 로 쓸 수 있고, 그 행렬은 **표준기저가 어디로 가는지**로 정해짐:
```math
A = \big[\, T(\mathbf{e}_1) \;\; T(\mathbf{e}_2) \;\; \cdots \;\; T(\mathbf{e}_n) \,\big]
```
- 왜? $`\mathbf{x} = x_1\mathbf{e}_1 + \cdots + x_n\mathbf{e}_n`$ 이니까 $`T(\mathbf{x}) = x_1T(\mathbf{e}_1) + \cdots + x_nT(\mathbf{e}_n)`$ (4.2의 열 관점과 같음)

#### 추가 정리: 행렬의 열을 구하는 법
- $`A`$ 의 첫째 **열**이 $`T(\mathbf{e}_1)`$, 둘째 **열**이 $`T(\mathbf{e}_2)`$. 행으로 쓰지 않도록 주의한다.
- $`T(\mathbf{e}_2)`$ 가 직접 주어지지 않으면 선형성으로 구한다. $`T(1,0)`$ 과 $`T(1,1)`$ 을 알면
```math
T(0,1) = T(1,1) - T(1,0)
```

### 6.3 대표적인 2차원 변환
| 변환 | 행렬 | $`\mathbf{e}_1 \to`$ | $`\mathbf{e}_2 \to`$ |
|---|---|---|---|
| 크기 조절 | $`\begin{bmatrix} s_x & 0 \\ 0 & s_y \end{bmatrix}`$ | $`(s_x, 0)`$ | $`(0, s_y)`$ |
| 회전 (반시계 θ) | $`\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}`$ | $`(\cos\theta, \sin\theta)`$ | $`(-\sin\theta, \cos\theta)`$ |
| x축 대칭 | $`\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}`$ | $`(1, 0)`$ | $`(0, -1)`$ |
| 전단 (shear) | $`\begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix}`$ | $`(1, 0)`$ | $`(k, 1)`$ |
| x축 정사영 | $`\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}`$ | $`(1, 0)`$ | $`(0, 0)`$ |

#### 추가 정리: 변환 이름 판별
행렬을 보고 이름을 붙일 때는 $`\mathbf{e}_1, \mathbf{e}_2`$ 가 **어디로 가는지**부터 확인한다. 위 표에 없는 대칭들:

| 변환 | $`\mathbf{e}_1 \to`$ | $`\mathbf{e}_2 \to`$ |
|---|---|---|
| y축 대칭 | $`(-1, 0)`$ | $`(0, 1)`$ |
| $`y=x`$ 대칭 | $`(0, 1)`$ | $`(1, 0)`$ |
| $`y=-x`$ 대칭 | $`(0, -1)`$ | $`(-1, 0)`$ |
| 원점 대칭 (180° 회전) | $`(-1, 0)`$ | $`(0, -1)`$ |

- **전단**: $`(x, y) \to (x+ky,\ y)`$. $`y`$ 는 그대로이고 $`x`$ 가 $`y`$ 에 비례해서 밀려, 직사각형이 평행사변형이 된다. $`\det = 1`$ 이라 넓이는 그대로이고, 역변환은 $`k`$ 를 $`-k`$ 로 바꾼 전단.
- **정사영**: 축으로 **수직으로 내린 그림자**. x축 정사영은 $`(x, y) \to (x, 0)`$, y축 정사영은 $`(x, y) \to (0, y)`$. 서로 다른 점이 한 점으로 겹치므로 되돌릴 수 없다.

### 6.4 합성과 역변환
- **합성**: $`T_1`$ 다음 $`T_2`$ 를 하면 $`T_2(T_1(\mathbf{x})) = (A_2A_1)\mathbf{x}`$ → 행렬 곱 (**오른쪽부터 적용**)
- 행렬 곱이 교환법칙이 안 되는 이유 = "회전 후 대칭" ≠ "대칭 후 회전"
- **역변환**: $`A`$ 가 가역이면 $`T^{-1}(\mathbf{y}) = A^{-1}\mathbf{y}`$ 로 되돌릴 수 있음
  - 정사영처럼 정보가 사라지는 변환($`\det = 0`$)은 되돌릴 수 없음
- $`|\det A|`$ = 변환 후 넓이(부피)가 몇 배가 되는지

#### 추가 정리: 도형의 변환과 넓이
- 새 꼭짓점은 각 꼭짓점에 $`A`$ 를 곱해서 구한다. 단위 정사각형이라면 $`(1,0)`$ → 첫째 열, $`(0,1)`$ → 둘째 열, $`(1,1)`$ → 두 열의 합.
- 새 넓이 = $`|\det A|`$ × 원래 넓이. $`\det A < 0`$ 이면 도형의 **방향이 뒤집힌다**.
- 90° 회전 $`R`$ 을 반복하면 $`R^2`$ 는 원점 대칭(180°), $`R^4 = I`$ 는 항등변환(360°).
- 회전과 대칭은 벡터의 **길이를 바꾸지 않는다**.

### 6.5 딥러닝과의 연결
- 완전연결층 $`\mathbf{y} = W\mathbf{x} + \mathbf{b}`$ : 선형 변환 + 평행이동(아핀 변환)
- 선형 변환만 여러 겹 쌓으면 $`W_3W_2W_1 = W`$ 하나와 같아짐 → 그래서 사이에 **비선형 활성화 함수(ReLU 등)** 가 꼭 필요 (CS231n 3주차 신경망)

---

## 7. NumPy로 확인하기

```python
import numpy as np

u = np.array([1, 2, 3])
v = np.array([4, -5, 6])

# 내적
print(u @ v)                 # 12
print(np.dot(u, v))          # 12

# 노름
w = np.array([3, -4])
print(np.linalg.norm(w, 1))        # 7.0  (L1)
print(np.linalg.norm(w))           # 5.0  (L2, 기본값)
print(np.linalg.norm(w, np.inf))   # 4.0  (L∞)

# 코사인 유사도
cos = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
print(cos)                   # 약 0.37

# 정사영
proj = (u @ v) / (v @ v) * v
print(proj)

# kNN 스타일 거리 (L1 / L2)
print(np.sum(np.abs(u - v)))         # L1 거리
print(np.sqrt(np.sum((u - v) ** 2))) # L2 거리

# 행렬 곱 (교환법칙 X)
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)                 # [[19 22] [43 50]]
print(B @ A)                 # [[23 34] [31 46]]  → AB ≠ BA

# 역행렬
M = np.array([[4, 7], [2, 6]])
print(np.linalg.det(M))      # 10.0
print(np.linalg.inv(M))      # [[ 0.6 -0.7] [-0.2  0.4]]
print(M @ np.linalg.inv(M))  # 단위행렬 I
b = np.array([1, 2])
print(np.linalg.solve(M, b)) # Mx = b 의 해 (inv 보다 권장)

# 선형 변환: 90도 회전
theta = np.pi / 2
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print(np.round(R @ np.array([1, 0])))   # [0. 1.]  e1 → e2
```

---

## 8. 한 줄 요약
- **벡터** = 숫자의 나열 = 공간 속 화살표. 덧셈과 스칼라배로 선형결합을 만든다.
- **내적** = 두 벡터가 얼마나 같은 방향인지를 나타내는 스칼라. 0이면 직교.
- **노름** = 벡터의 길이. $`L_1`$, $`L_2`$, $`L_\infty`$ 가 대표적이고, 노름으로 거리를 정의한다.
- **행렬 곱** = 원소 하나하나가 (행)·(열) 내적. 결합법칙 O, 교환법칙 X.
- **역행렬** = 곱해서 $`I`$ 가 되는 행렬. $`\det \ne 0`$ 일 때만 존재.
- **선형 변환** = 선형결합을 보존하는 함수 = 행렬 곱. 행렬의 열 = 기저벡터가 가는 곳.
- **정사영** = 결과가 벡터. 코사인 유사도는 숫자.
- **행렬식** = 넓이가 $`|\det A|`$ 배. 0이면 서로 다른 점이 겹쳐서 되돌릴 수 없다.

## 9. 스스로 확인 문제
1. $`\mathbf{a}=[2,1,-1]`$, $`\mathbf{b}=[1,-2,0]`$ 은 직교하는가?
2. $`\mathbf{v}=[1,2,2]`$ 의 $`L_1, L_2, L_\infty`$ 노름은?
3. $`\mathbf{v}=[1,2,2]`$ 방향의 단위벡터는?
4. 왜 코사인 유사도는 벡터의 크기에 영향을 받지 않을까?
5. $`A`$ 가 3×2, $`B`$ 가 2×4 행렬일 때 $`AB`$ 와 $`BA`$ 는 계산 가능한가? 가능하면 크기는?
6. $`\begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix}`$ 의 역행렬은?
7. $`\begin{bmatrix} 2 & 4 \\ 1 & 2 \end{bmatrix}`$ 의 역행렬이 존재하지 않는 이유는?
8. $`T(x, y) = (x + 1, y)`$ 는 선형 변환인가?
9. $`\mathbf{e}_1 \to (2, 1)`$, $`\mathbf{e}_2 \to (-1, 3)`$ 으로 보내는 선형 변환의 행렬은? 이때 $`T(1, 1)`$ 은?

<details>
<summary>정답</summary>

1. $`2 - 2 + 0 = 0`$ → 직교 ✅
2. $`L_1 = 5`$, $`L_2 = 3`$, $`L_\infty = 2`$
3. $`[1/3, 2/3, 2/3]`$
4. 분모에서 각 벡터의 노름으로 나눠 크기를 1로 정규화하기 때문
5. $`AB`$ 는 가능, 크기 3×4. $`BA`$ 는 (2×4)(3×2) 라서 4 ≠ 3 → 불가능
6. $`\det = 6 - 5 = 1`$ → $`\begin{bmatrix} 3 & -1 \\ -5 & 2 \end{bmatrix}`$
7. $`\det = 4 - 4 = 0`$ (두 열이 평행 = 일차종속)
8. ❌ $`T(0,0) = (1,0) \ne (0,0)`$ 이므로 선형 변환이 아님 (평행이동)
9. $`A = \begin{bmatrix} 2 & -1 \\ 1 & 3 \end{bmatrix}`$, $`T(1,1) = (2-1,\ 1+3) = (1, 4)`$

</details>
