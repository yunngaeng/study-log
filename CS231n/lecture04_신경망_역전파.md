# CS231n Lecture 4 — 신경망, 역전파

> 자료: Stanford CS231n (2025-04-10) `CS231n_2025_lecture_4.pdf` · 0장은 Lecture 3 (2025-04-08) · 괄호 안 p.번호는 슬라이드 아래에 적힌 번호 (PDF 쪽수보다 1~5 큼)
> 이전 강의: 이미지 분류, 손실 함수 · 다음 강의: 합성곱 신경망(CNN)

**전체 흐름**: 점수 계산(신경망) → 손실 계산 → 기울기 계산(**역전파**) → $`W`$ 수정(**경사하강법**) → 반복

---

## 0. 먼저 알아야 할 것: 경사하강법 (Lecture 3)

### 0.1 아이디어
- 손실 $`L`$ 은 가중치 $`W`$ 의 함수. 손실이 가장 작아지는 $`W`$ 를 찾고 싶다.
- 산에서 눈을 가리고 내려가는 것과 같다. 발밑의 경사를 느끼고 **가장 가파른 내리막**으로 한 걸음씩 간다.
- **기울기(gradient)** $`\nabla_W L`$ : 각 가중치를 조금 바꿀 때 손실이 얼마나 변하는지 모은 벡터. 손실이 가장 빨리 **커지는** 방향이라서 **반대로** 간다.

```math
W \leftarrow W - \eta \, \nabla_W L
```

- $`\eta`$ : **학습률(learning rate)**. 한 걸음의 크기이고 하이퍼파라미터다. 너무 크면 발산하고, 너무 작으면 학습이 느리다.
- 예) $`L = w^2`$, $`w = 3`$, $`\eta = 0.1`$ → 기울기 $`2w = 6`$ → 새 $`w = 3 - 0.1 \times 6 = 2.4`$. 손실은 9 → 5.76

### 0.2 기울기를 구하는 두 방법 (L3 p.48)
| | 수치적 (numerical) | 해석적 (analytic) |
|---|---|---|
| 방법 | $`W`$ 를 하나씩 $`h`$ 만큼 바꿔 손실 변화를 잼 | 미분 공식으로 계산 |
| 특징 | 느림, 근삿값, 구현이 쉬움 | 빠름, 정확함, 실수하기 쉬움 |

- 실제로는 해석적 방법을 쓰고, 수치적 방법으로 맞는지 검사한다 = **기울기 검사(gradient check)**
- 신경망에서 해석적 기울기를 효율적으로 구하는 방법이 이번 강의의 **역전파**다

### 0.3 SGD와 개선된 방법들
- **SGD (확률적 경사하강법)**: 전체 데이터 대신 **미니배치**(32, 64, 128개 등)로 기울기를 근사한다. N이 크면 전체를 매번 계산하기에는 너무 비싸기 때문이다.

| 방법 | 핵심 |
|---|---|
| SGD | 현재 기울기만 보고 이동. 지그재그로 움직이거나 안장점에서 멈출 수 있음 |
| SGD + Momentum | 이전에 움직이던 속도를 유지 (보통 $`\rho = 0.9`$) |
| RMSProp | 가중치마다 걸음 크기를 조절. 가파른 쪽은 줄이고 완만한 쪽은 키움 |
| **Adam** | Momentum + RMSProp + 편향 보정. **무난한 기본 선택** |

---

## 1. 신경망 (Neural Network)

### 1.1 정의
선형 분류기 사이에 **비선형 함수**를 끼워서 쌓은 것:

| | 식 |
|---|---|
| 선형 분류기 | $`f = W\mathbf{x}`$ |
| 2층 신경망 | $`f = W_2 \max(0, W_1\mathbf{x})`$ |
| 3층 신경망 | $`f = W_3 \max(0, W_2 \max(0, W_1\mathbf{x}))`$ |

- 실제로는 층마다 편향 $`\mathbf{b}`$ 도 더한다
- 정확한 이름은 **완전연결 신경망(fully-connected network)** 또는 **다층 퍼셉트론(MLP)**
- 층수는 **가중치가 있는 층**만 센다. 2층 신경망 = 은닉층 1개

### 1.2 크기 예시 (CIFAR-10)
$`\mathbf{x}`$ (3072) → $`W_1`$ (100 × 3072) → $`\mathbf{h}`$ (100) → $`W_2`$ (10 × 100) → $`\mathbf{s}`$ (10)

- 선형 분류기는 템플릿이 클래스당 1개라 모두 10개. 여기서는 $`W_1`$ 이 템플릿 **100개**를 배우고, 여러 클래스가 **나눠 쓴다**.

### 1.3 왜 비선형이 필요한가 (p.25~26, 31~32)
- 원 모양으로 섞인 데이터는 직선으로 못 나눈다. 좌표를 $`(x, y) \to (r, \theta)`$ 로 바꾸면 나눌 수 있다. 신경망은 이런 **변환을 스스로 배운다**.
- 활성화 함수가 없으면 아무리 쌓아도 **다시 선형 분류기**가 된다:

```math
f = W_2 W_1 \mathbf{x} = W_3 \mathbf{x} \qquad (W_3 = W_2 W_1)
```

### 1.4 활성화 함수 (Activation Function)
| 이름 | 식 | 메모 |
|---|---|---|
| **ReLU** | $`\max(0, x)`$ | 대부분의 문제에서 좋은 기본 선택 |
| Leaky ReLU | $`\max(0.1x, x)`$ | 음수에서도 기울기가 0이 아님 |
| Sigmoid | $`\sigma(x) = \dfrac{1}{1+e^{-x}}`$ | 출력 0~1 |
| Tanh | $`\dfrac{e^x - e^{-x}}{e^x + e^{-x}}`$ | 출력 -1~1 |

이 밖에 ELU, GELU, SiLU도 있다.

### 1.5 크기 정하기 (p.41~42)
- 뉴런이 많을수록 더 복잡한 경계를 표현할 수 있다
- ⚠️ 과적합을 막으려고 신경망을 줄이지 말 것. 대신 **정규화를 더 강하게** 한다.

### 1.6 뇌와의 비유
- 입력에 가중치를 곱해 더하고 활성화 함수를 통과시키는 모습이 뉴런과 비슷하다
- 하지만 실제 뉴런은 훨씬 복잡하므로 비유는 조심해서 써야 한다

---

## 2. 왜 역전파가 필요한가

```math
\mathbf{s} = W_2 \max(0, W_1\mathbf{x}), \qquad L = \frac{1}{N}\sum_i L_i + \lambda R(W_1) + \lambda R(W_2)
```

- 경사하강법을 하려면 $`\dfrac{\partial L}{\partial W_1}`$, $`\dfrac{\partial L}{\partial W_2}`$ 가 필요하다
- 손으로 식을 전개하면? 너무 길고, 손실을 바꾸면 처음부터 다시 해야 하고, 큰 모델에서는 불가능하다
- 해결책: **계산 그래프 + 역전파**. 계산을 작은 연산(노드)으로 쪼개고 연쇄 법칙을 뒤에서부터 적용한다.

---

## 3. 역전파 (Backpropagation)

### 3.1 핵심 규칙
```math
\underbrace{\frac{\partial L}{\partial x}}_{\text{downstream}} = \underbrace{\frac{\partial L}{\partial z}}_{\text{upstream}} \times \underbrace{\frac{\partial z}{\partial x}}_{\text{local}}
```

| 용어 | 의미 |
|---|---|
| upstream gradient | 뒤(출력 쪽)에서 넘어온 기울기 |
| local gradient | 이 노드의 출력을 입력으로 미분한 값 |
| downstream gradient | 둘을 곱해서 앞(입력 쪽)으로 넘기는 기울기 |

- 각 노드는 **자기 연산의 미분만** 알면 된다. 전체 식을 알 필요가 없다.

### 3.2 예제 1: $`f = (x+y)z`$ (p.59~74)
$`x = -2,\ y = 5,\ z = -4`$

**순전파**: $`q = x + y = 3`$, $`f = qz = -12`$

**역전파** (뒤에서부터):

| 구할 값 | 계산 | 결과 |
|---|---|---|
| $`\partial f / \partial f`$ | 시작은 항상 1 | 1 |
| $`\partial f / \partial z`$ | $`= q`$ | 3 |
| $`\partial f / \partial q`$ | $`= z`$ | -4 |
| $`\partial f / \partial x`$ | $`(\partial f/\partial q)(\partial q/\partial x) = -4 \times 1`$ | **-4** |
| $`\partial f / \partial y`$ | $`(\partial f/\partial q)(\partial q/\partial y) = -4 \times 1`$ | **-4** |

- 의미: $`x`$ 를 아주 조금 키우면 $`f`$ 는 그 4배만큼 줄어든다

### 3.3 예제 2: 시그모이드 (p.81~100)
```math
f = \sigma(w_0x_0 + w_1x_1 + w_2), \qquad \frac{d\sigma(x)}{dx} = (1-\sigma(x))\,\sigma(x)
```
$`w_0 = 2,\ x_0 = -1,\ w_1 = -3,\ x_1 = -2,\ w_2 = -3`$

- **순전파**: $`-2 + 6 - 3 = 1`$ → $`\sigma(1) = 0.73`$
- **역전파**: 시그모이드를 지나면 $`1 \times (1-0.73)(0.73) \approx 0.2`$. 덧셈은 0.2를 그대로 전달한다.

| $`w_0`$ | $`x_0`$ | $`w_1`$ | $`x_1`$ | $`w_2`$ |
|---|---|---|---|---|
| 0.2 × (-1) = **-0.2** | 0.2 × 2 = **0.4** | 0.2 × (-2) = **-0.4** | 0.2 × (-3) = **-0.6** | **0.2** |

- 그래프를 쪼개는 방법은 여러 가지다. 시그모이드처럼 **미분이 간단한 덩어리**는 한 노드로 묶으면 편하다.

### 3.4 게이트별 패턴 (p.101~104)
| 게이트 | 역할 | 예시 |
|---|---|---|
| 덧셈 (+) | **분배**: 그대로 나눠 줌 | upstream 2 → 2, 2 |
| 곱셈 (×) | **교환**: 상대방 입력값을 곱함 | 입력 2, 3 · upstream 5 → 15, 10 |
| 복사 (copy) | **합산**: 갈라진 곳의 기울기를 더함 | 4, 2 → 6 |
| max | **길 선택**: 큰 쪽에만 전달 | 입력 4, 5 · upstream 9 → 0, 9 |

> 💡 이 표만 외우면 미분 공식을 쓰지 않고도 그래프에 기울기를 바로 적을 수 있다

### 3.5 구현: forward / backward (p.105~119)
- 노드마다 두 함수를 만든다
  - `forward`: 결과를 계산하고 역전파에 필요한 값을 **저장**한다
  - `backward`: upstream을 받아 local을 곱해서 돌려준다
- PyTorch의 연산들도 이런 구조다. 그래서 `loss.backward()` 한 줄로 모든 기울기가 나온다.

---

## 4. 벡터와 행렬의 역전파

### 4.1 미분의 모양 (p.121~123)
| 입력 → 출력 | 미분 | 크기 |
|---|---|---|
| 스칼라 → 스칼라 | 도함수 | 숫자 하나 |
| 벡터 → 스칼라 | 기울기 (gradient) | 입력과 같음 |
| 벡터 → 벡터 | **야코비안 (Jacobian)** | $`D_x \times D_z`$ |

- 규칙은 그대로다. 곱하기가 **행렬-벡터 곱**으로 바뀔 뿐이다.
- ⭐ 손실 $`L`$ 은 항상 스칼라 → $`\dfrac{\partial L}{\partial x}`$ 의 **모양은 항상 $`x`$ 와 같다**

### 4.2 ReLU 예시 (p.132~138)
| | 값 |
|---|---|
| 입력 $`\mathbf{x}`$ | $`[1, -2, 3, -1]`$ |
| 출력 $`\mathbf{z} = \max(0, \mathbf{x})`$ | $`[1, 0, 3, 0]`$ |
| upstream $`\partial L/\partial \mathbf{z}`$ | $`[4, -1, 5, 9]`$ |
| 결과 $`\partial L/\partial \mathbf{x}`$ | $`[4, 0, 5, 0]`$ |

- 입력이 양수인 자리는 통과, 음수인 자리는 0
- 야코비안은 대각선만 값이 있으므로 **직접 만들지 않고** 위 규칙으로 바로 계산한다

### 4.3 행렬 곱 (p.143~150)
$`Y = XW`$ 이고 $`X`$ 가 $`N \times D`$, $`W`$ 가 $`D \times M`$ 일 때:

```math
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}\, W^T, \qquad \frac{\partial L}{\partial W} = X^T\, \frac{\partial L}{\partial Y}
```

- 곱셈 게이트의 "상대방을 곱한다"와 같은 원리다
- 외우는 법: **모양이 맞는 방법이 하나뿐**이다. $`[N \times D] = [N \times M][M \times D]`$
- 야코비안을 직접 만들면 $`N=64,\ D=M=4096`$ 일 때 하나에 약 256GB가 필요하다. 그래서 위 공식을 쓴다.

> ⚠️ 슬라이드의 숫자 예시는 $`XW`$ 를 직접 계산하면 적혀 있는 $`Y`$ 와 맞지 않는다. 공식과 모양만 보면 된다.

---

## 5. NumPy로 확인하기

```python
import numpy as np

# 1) 경사하강법: L = w^2
w = 3.0
for _ in range(3):
    w -= 0.1 * 2 * w
    print(round(w, 3), end=' ')      # 2.4 1.92 1.536
print()

# 2) 예제 2 역전파
w0, x0, w1, x1, w2 = 2., -1., -3., -2., -3.
f = 1 / (1 + np.exp(-(w0*x0 + w1*x1 + w2)))
g = f * (1 - f)                      # 시그모이드를 지난 기울기
print(round(f, 2))                   # 0.73
print([round(float(v), 1) for v in (g*x0, g*w0, g*x1, g*w1, g)])  # [-0.2, 0.4, -0.4, -0.6, 0.2]

# 3) 2층 신경망: 원 안쪽(1)과 바깥쪽(0) 구분하기
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 2))
y = (np.sum(X**2, axis=1) < 0.5).astype(int)
N = len(X)

def forward(W1, b1, W2, b2):
    h = np.maximum(0, X @ W1 + b1)
    s = h @ W2 + b2
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return h, p, -np.log(p[np.arange(N), y]).mean()

def backward(W2, h, p):
    ds = p.copy()
    ds[np.arange(N), y] -= 1         # 소프트맥스 손실의 기울기 = 확률 - 정답
    ds /= N
    dW2, db2 = h.T @ ds, ds.sum(axis=0)
    dh = ds @ W2.T
    dh[h <= 0] = 0                   # ReLU: 꺼진 자리는 0
    return X.T @ dh, dh.sum(axis=0), dW2, db2

P = [0.1 * rng.standard_normal((2, 16)), np.zeros(16),
     0.1 * rng.standard_normal((16, 2)), np.zeros(2)]

# 기울기 검사: 수치적 기울기와 비교
h, p, loss = forward(*P)
grads = backward(P[2], h, p)
eps = 1e-6                           # 너무 크면 ReLU가 꺾이는 0을 넘어가서 틀리게 나옴
P[0][0, 0] += eps; up = forward(*P)[2]
P[0][0, 0] -= 2 * eps; down = forward(*P)[2]
P[0][0, 0] += eps
print(abs((up - down) / (2 * eps) - grads[0][0, 0]) < 1e-7)   # True
print(round(loss, 2))                # 0.69  (= log 2, 클래스가 2개라서)

for _ in range(3000):
    h, p, loss = forward(*P)
    for param, grad in zip(P, backward(P[2], h, p)):
        param -= 0.5 * grad          # 경사하강법
h, p, loss = forward(*P)
print((p.argmax(axis=1) == y).mean() > 0.95)   # True  (학습 데이터 정확도)
print(round(max(y.mean(), 1 - y.mean()), 3))   # 0.625  (한 클래스로만 찍을 때의 정확도)
```

---

## 6. 예상 질문
| 질문 | 답 |
|---|---|
| 활성화 함수를 빼면? | $`W_2W_1`$ 이 행렬 하나로 합쳐져 선형 분류기와 같아진다 |
| 경사하강법과 역전파의 차이는? | 역전파는 기울기를 **구하는** 방법, 경사하강법은 그 기울기로 가중치를 **고치는** 방법 |
| 왜 뒤에서부터 계산하나? | 손실이 스칼라 하나라서, 뒤에서 한 번만 훑으면 모든 가중치의 기울기가 나온다 |
| 순전파 때 값을 왜 저장하나? | local gradient 계산에 입력값이 필요하다 (예: 곱셈 게이트) |
| 한 변수가 여러 곳에 쓰이면? | 각 경로에서 온 기울기를 **더한다** |

---

## 7. 한 줄 요약
- **경사하강법** = 기울기의 반대 방향으로 학습률만큼 이동. $`W \leftarrow W - \eta \nabla_W L`$
- **신경망** = 선형층 + 비선형 함수를 쌓은 것. 비선형이 없으면 선형 분류기와 같다.
- **ReLU** = $`\max(0, x)`$. 활성화 함수의 기본 선택.
- **역전파** = 연쇄 법칙을 뒤에서부터 적용. downstream = upstream × local
- **게이트** = 덧셈은 분배, 곱셈은 교환, 복사는 합산, max는 길 선택.
- **행렬 곱** = $`\partial L/\partial X = (\partial L/\partial Y)W^T`$, $`\partial L/\partial W = X^T(\partial L/\partial Y)`$. 모양으로 외운다.
