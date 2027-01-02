# 선형대수 5주차: 최소제곱법

---

## 1. 문제

식이 미지수보다 많으면 $`A\mathbf{x}=\mathbf{b}`$ 는 보통 해가 없다. 그래서 **오차가 가장 작은** $`\hat{\mathbf{x}}`$ 를 찾는다.

```math
\hat{\mathbf{x}}=\arg\min_{\mathbf{x}}\|\mathbf{b}-A\mathbf{x}\|^2
```

> **정확히 맞출 수 없으니 오차 제곱의 합을 최소로 만들자**

---

## 2. 정규방정식

```math
A^TA\hat{\mathbf{x}}=A^T\mathbf{b}
```

$`A`$ 의 열이 일차독립이면 $`A^TA`$ 의 역행렬이 있어 해가 하나로 정해진다.

```math
\hat{\mathbf{x}}=(A^TA)^{-1}A^T\mathbf{b}
```

### 유도 (기하)

- $`A\mathbf{x}`$ 로 만들 수 있는 벡터는 $`A`$ 의 **열공간** 안에만 있음
- 열공간에서 $`\mathbf{b}`$ 에 가장 가까운 점은 $`\mathbf{b}`$ 의 **정사영**
- 그때 오차 $`\mathbf{e}=\mathbf{b}-A\hat{\mathbf{x}}`$ 는 열공간에 수직 → $`A^T(\mathbf{b}-A\hat{\mathbf{x}})=\mathbf{0}`$

### 유도 (미분)

$`\|\mathbf{b}-A\mathbf{x}\|^2`$ 의 기울기 $`-2A^T(\mathbf{b}-A\mathbf{x})`$ 를 0으로 놓으면 같은 식이 나온다.

---

## 3. 직선 맞추기

점 $`(x_i,y_i)`$ 에 $`y=c+dx`$ 를 맞출 때

```math
A=\begin{bmatrix}1&x_1\\1&x_2\\\vdots&\vdots\end{bmatrix},\qquad
\mathbf{x}=\begin{bmatrix}c\\d\end{bmatrix},\qquad
\mathbf{b}=\begin{bmatrix}y_1\\y_2\\\vdots\end{bmatrix}
```

**예:** 점 $`(0,1),(1,1),(2,4)`$

1. $`A=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},\quad \mathbf{b}=\begin{bmatrix}1\\1\\4\end{bmatrix}`$
2. $`A^TA=\begin{bmatrix}3&3\\3&5\end{bmatrix},\quad A^T\mathbf{b}=\begin{bmatrix}6\\9\end{bmatrix}`$
3. $`3c+3d=6,\ 3c+5d=9`$ → $`d=1.5,\ c=0.5`$

**답: $`y=0.5+1.5x`$**

- 예측값 $`(0.5,\,2,\,3.5)`$, 오차 $`\mathbf{e}=(0.5,\,-1,\,0.5)`$, 오차 제곱합 $`1.5`$
- 검산: $`\mathbf{e}`$ 와 $`A`$ 의 각 열의 내적이 0 → $`0.5-1+0.5=0`$, $`0-1+1=0`$

포물선 $`y=c+dx+ex^2`$ 은 $`A`$ 에 $`x_i^2`$ 열만 추가하면 된다. **"선형"은 $`x`$ 가 아니라 계수 $`c,d,e`$ 에 대해 선형**이라는 뜻.

---

## 4. 정사영 행렬

```math
\hat{\mathbf{b}}=A\hat{\mathbf{x}}=P\mathbf{b},\qquad P=A(A^TA)^{-1}A^T
```

- $`P^2=P`$ (한 번 더 내려도 그대로), $`P^T=P`$
- 벡터 $`\mathbf{a}`$ 하나에 정사영하면 $`\dfrac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{a}\cdot\mathbf{a}}\mathbf{a}`$

---

## 5. 다른 계산법

| 방법 | 식 | 특징 |
|---|---|---|
| 정규방정식 | $`A^TA\hat{\mathbf{x}}=A^T\mathbf{b}`$ | 손계산에 편함. 열끼리 비슷하면 수치 오차가 커짐 |
| QR 분해 | $`A=QR`$ → $`R\hat{\mathbf{x}}=Q^T\mathbf{b}`$ | 더 안정적 |
| SVD (유사역행렬) | $`\hat{\mathbf{x}}=A^+\mathbf{b},\ A^+=V\Sigma^+U^T`$ | 열이 일차종속이어도 가능 |

- $`\Sigma^+`$ : 0이 아닌 특잇값만 역수로 바꾸고 전치한 것
- 열이 일차종속이면 해가 무수히 많은데, SVD는 그중 **길이가 가장 짧은 해**를 줌

---

## 6. PCA와 차이

| | 최소제곱법 | PCA 제1주성분 |
|---|---|---|
| 줄이는 오차 | **세로 방향** ($`y`$ 오차) | 직선까지의 **수직 거리** |
| $`x,y`$ 역할 | $`x`$ 로 $`y`$ 를 예측 | 구분 없음 |

---

## 7. 주의할 점

- 상수항 $`c`$ 를 쓰려면 $`A`$ 에 **1로 된 열**을 넣어야 함
- $`A`$ 가 정사각행렬이 아니면 $`A^{-1}`$ 이 없으므로 $`(A^TA)^{-1}`$ 을 $`A^{-1}(A^T)^{-1}`$ 로 쪼개면 안 됨
- $`A\hat{\mathbf{x}}`$ 는 보통 $`\mathbf{b}`$ 와 같지 않음. 같은 것은 정사영 $`\hat{\mathbf{b}}`$
- 오차를 제곱하므로 **이상치에 민감**
