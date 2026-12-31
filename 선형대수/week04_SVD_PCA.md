# 선형대수 4주차: SVD와 PCA

---

## 1. SVD (특잇값 분해)

```math
A=U\Sigma V^T
```

> **어떤 행렬이든 "회전 → 축 방향으로 늘이기 → 회전"으로 쪼갤 수 있다** (회전에는 반사도 포함)

$`A`$ 가 $`m\times n`$ 일 때

| 행렬 | 크기 | 내용 |
|---|---|---|
| $`V`$ | $`n\times n`$ 직교행렬 | 입력 쪽 방향 (오른쪽 특이벡터) |
| $`\Sigma`$ | $`m\times n`$ 대각 | 특잇값 $`\sigma_1\ge\sigma_2\ge\cdots\ge0`$ |
| $`U`$ | $`m\times m`$ 직교행렬 | 출력 쪽 방향 (왼쪽 특이벡터) |

- 한 줄로 쓰면 $`A\mathbf{v}_i=\sigma_i\mathbf{u}_i`$ : $`\mathbf{v}_i`$ 를 넣으면 $`\mathbf{u}_i`$ 방향으로 $`\sigma_i`$ 배

### 고유값 분해와 비교

| | 고유값 분해 $`PDP^{-1}`$ | SVD $`U\Sigma V^T`$ |
|---|---|---|
| 가능한 행렬 | 대각화 가능한 정사각행렬 | **모든 행렬** |
| 대각 값 | 음수·복소수도 가능 | 항상 0 이상 |
| 방향 | $`P`$ 하나 (직교가 아닐 수 있음) | $`U,V`$ 두 개 (항상 직교) |

---

## 2. 구하는 법

$`A^TA=V(\Sigma^T\Sigma)V^T`$ 이므로 3주차의 **대칭행렬 대각화** 문제가 된다.

1. $`A^TA`$ 의 고유값 $`\lambda_i`$ 를 구해 큰 순서로 정렬
2. $`\sigma_i=\sqrt{\lambda_i}`$
3. 고유벡터를 길이 1로 만들어 $`V`$ 의 열로
4. $`\mathbf{u}_i=\dfrac{A\mathbf{v}_i}{\sigma_i}`$ ($`\sigma_i\neq0`$ 일 때. 모자란 열은 직교하는 단위벡터로 채움)

**예:** $`A=\begin{bmatrix}3&0\\4&5\end{bmatrix}`$

- $`A^TA=\begin{bmatrix}25&20\\20&25\end{bmatrix}`$ → $`\lambda=45,\,5`$ → $`\sigma=3\sqrt5,\,\sqrt5`$
- $`\mathbf{v}_1=\frac{1}{\sqrt2}(1,1),\quad \mathbf{v}_2=\frac{1}{\sqrt2}(1,-1)`$
- $`\mathbf{u}_1=\frac{1}{\sqrt{10}}(1,3),\quad \mathbf{u}_2=\frac{1}{\sqrt{10}}(3,-1)`$

```math
A=\frac{1}{\sqrt{10}}\begin{bmatrix}1&3\\3&-1\end{bmatrix}
\begin{bmatrix}3\sqrt5&0\\0&\sqrt5\end{bmatrix}
\frac{1}{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}
```

검산: $`\sigma_1\sigma_2=15=|\det A|`$ (정사각행렬일 때)

---

## 3. 성질

- **rank = 0이 아닌 특잇값의 개수**
- $`\sum\sigma_i^2`$ = 모든 원소의 제곱합
- $`A^TA`$ 와 $`AA^T`$ 의 0이 아닌 고유값은 같음 ($`\sigma_i^2`$)
- $`A`$ 가 대칭이면 $`\sigma_i=|\lambda_i|`$

---

## 4. 저랭크 근사

SVD는 rank 1 행렬의 합으로 풀어 쓸 수 있다.

```math
A=\sigma_1\mathbf{u}_1\mathbf{v}_1^T+\sigma_2\mathbf{u}_2\mathbf{v}_2^T+\cdots
```

앞의 $`k`$ 개만 남긴 $`A_k`$ 가 **rank $`k`$ 이하 행렬 중 $`A`$ 에 가장 가깝다** (에카르트–영 정리).

- 오차 제곱합 = 버린 $`\sigma_i^2`$ 의 합
- 이미지 압축: $`m\times n`$ 개 대신 $`k(m+n+1)`$ 개만 저장

**예 (위의 A, k=1):** $`A_1=\begin{bmatrix}1.5&1.5\\4.5&4.5\end{bmatrix}`$, 오차 제곱합 $`=\sigma_2^2=5`$, 남은 비율 $`45/50=90\%`$

---

## 5. PCA (주성분 분석)

> **데이터가 가장 넓게 퍼진 방향을 찾아, 그 방향 몇 개만 남기는 차원 축소**

행 = 샘플 $`n`$ 개, 열 = 특성인 데이터 $`X`$ 에 대해

1. **중심화**: 각 열에서 평균을 뺌 → $`X_c`$
2. 공분산 행렬 $`C=\dfrac{1}{n-1}X_c^TX_c`$
3. $`C`$ 의 고유값·고유벡터를 큰 순서로 정렬
4. 위의 $`k`$ 개 고유벡터 $`V_k`$ 에 정사영: $`Z=X_cV_k`$

- **고유벡터 = 주성분 방향**, **고유값 = 그 방향의 분산**
- 설명된 분산 비율 $`=\lambda_i/\sum\lambda_j`$ → $`k`$ 를 고르는 기준
- 주성분끼리는 직교 ($`C`$ 가 대칭행렬이므로)

**예:** 점 $`(1,1),(2,3),(3,2),(4,4)`$

- 평균 $`(2.5,2.5)`$ → 중심화 $`(-1.5,-1.5),(-0.5,0.5),(0.5,-0.5),(1.5,1.5)`$
- $`C=\frac13\begin{bmatrix}5&4\\4&5\end{bmatrix}`$ → $`\lambda=3,\ \frac13`$
- 제1주성분 $`\frac{1}{\sqrt2}(1,1)`$, 설명된 분산 $`3/(10/3)=90\%`$
- 1차원으로 줄이면 $`Z=-\frac{3}{\sqrt2},\ 0,\ 0,\ \frac{3}{\sqrt2}`$

---

## 6. SVD와 PCA의 관계

$`X_c=U\Sigma V^T`$ 로 분해하면

```math
C=\frac{1}{n-1}X_c^TX_c=V\frac{\Sigma^T\Sigma}{n-1}V^T
```

- 주성분 방향 = $`X_c`$ 의 **$`V`$**
- 분산 $`\lambda_i=\dfrac{\sigma_i^2}{n-1}`$
- 공분산을 직접 만들지 않아도 되고 수치적으로 더 안정적이라, 실제로는 SVD로 PCA를 많이 계산함

---

## 7. 주의할 점

- $`\sigma`$ 는 $`A^TA`$ 고유값의 **제곱근**. 루트를 빼먹지 말기
- 마지막은 $`V`$ 가 아니라 **$`V^T`$**
- $`\mathbf{u}_i`$ 를 따로 고유벡터로 구하면 부호가 안 맞을 수 있음 → $`A\mathbf{v}_i/\sigma_i`$ 로 구하기
- PCA는 **중심화를 먼저** 해야 함
- 특성의 단위가 다르면(키 cm, 몸무게 kg) 표준화도 고려. 안 하면 숫자가 큰 특성이 주성분을 차지함
- PCA는 분산이 큰 방향을 찾을 뿐, 분류에 유용한 방향이라는 보장은 없음
