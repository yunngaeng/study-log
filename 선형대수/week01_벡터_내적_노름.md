# 선형대수 1주차 — 벡터, 내적, 노름

> 📅 2026-12-16 · 기초 역량 학습 (IC & SRI Lab)
> 다음 주: 행렬 곱, 역행렬, 선형 변환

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

---

## 4. NumPy로 확인하기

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
```

---

## 5. 한 줄 요약
- **벡터** = 숫자의 나열 = 공간 속 화살표. 덧셈과 스칼라배로 선형결합을 만든다.
- **내적** = 두 벡터가 얼마나 같은 방향인지를 나타내는 스칼라. 0이면 직교.
- **노름** = 벡터의 길이. $`L_1`$, $`L_2`$, $`L_\infty`$ 가 대표적이고, 노름으로 거리를 정의한다.

## 6. 스스로 확인 문제
1. $`\mathbf{a}=[2,1,-1]`$, $`\mathbf{b}=[1,-2,0]`$ 은 직교하는가?
2. $`\mathbf{v}=[1,2,2]`$ 의 $`L_1, L_2, L_\infty`$ 노름은?
3. $`\mathbf{v}=[1,2,2]`$ 방향의 단위벡터는?
4. 왜 코사인 유사도는 벡터의 크기에 영향을 받지 않을까?

<details>
<summary>정답</summary>

1. $`2 - 2 + 0 = 0`$ → 직교 ✅
2. $`L_1 = 5`$, $`L_2 = 3`$, $`L_\infty = 2`$
3. $`[1/3, 2/3, 2/3]`$
4. 분모에서 각 벡터의 노름으로 나눠 크기를 1로 정규화하기 때문

</details>
