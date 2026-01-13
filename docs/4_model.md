# Step 4 — PolicyValueNet (model)

Summary

This step explains the neural network used in GambitNN and the math behind the
policy and value outputs. The aim is to give a clear, intuitive, and
mathematically grounded explanation so you can implement the same network or
reason about replacing / improving it.

# PolicyValueNet — what it does

`PolicyValueNet` accepts a board position encoded as a tensor of shape
`(C, 8, 8)` (C=13 planes in this project) and produces two things:

- `policy_logits` — an unnormalized score (logits) for every possible action in a
  fixed action space of size `POLICY_SIZE` (20,480 in this repo). After a
  softmax these become a probability distribution over the action indices.
- `value` — a scalar in [-1, 1] estimating the expected game outcome from White's
  perspective (+1 = white wins, -1 = black wins, 0 = draw).

Why both outputs?

- The policy head guides search by suggesting promising moves (priors).
- The value head provides an evaluation of leaf positions so the search has a
  fast estimate of who is winning without rolling out to the end of the game.

Both outputs are trained jointly to reinforce each other: the policy learns the
search-improved move distribution, and the value learns to predict game results.

# Architecture (recap)

- Input: tensor with shape `(13, 8, 8)` (12 piece planes + 1 side-to-move plane)
- Several convolutional layers (small number for this educational implementation)
  that produce a feature map with `channels` feature planes (default 64).
- Two separate heads:
  - Policy head: 1x1 conv → flatten → linear → logits (size POLICY_SIZE)
  - Value head: 1x1 conv → flatten → small MLP → scalar (tanh)

This is a standard design for AlphaZero-style policy-value networks.

# Math behind the outputs (easy, precise)

Notation

- Let x be the input tensor (board encoding).
- Let f_\theta(x) be the neural network with parameters \theta.
- The network outputs:
  - logits vector: z = z(x; \theta) in R^{K} where K = POLICY_SIZE
  - scalar value: v = v(x; \theta) in R (we squash it with tanh to keep in [-1,1])

From logits to probabilities (softmax)

- The policy head outputs logits z_i for i=1..K. Convert logits to probabilities
  using softmax:

  p_i = softmax(z)_i = exp(z_i) / \sum_{j=1}^{K} exp(z_j).

- In practice we rarely compute raw `p` during training; instead we combine
  `log_softmax` with a target distribution to compute the loss numerically
  stablely.

Policy target and cross-entropy loss

- At training time we have a target distribution \pi (derived from MCTS visit
  counts at that position). \pi is a probability distribution over the same
  K indices.

- The policy loss (cross-entropy) measures how different the predicted
  distribution is from the target:

  L_policy(\theta) = - \sum_{i=1}^{K} \pi_i \log p_i(\theta)

  In code, if `logits = z` and `logp = log_softmax(z)`, then
  policy_loss = - (\pi * logp).sum(dim=1).mean() over a batch.

Value target and regression loss

- The value target is a scalar z_target in {-1, 0, +1} representing the final
  game result from the perspective of the player to move at the stored state.

- We train the value head using mean squared error (MSE):

  L_value(\theta) = E[(v(x;\theta) - z_target)^2]

Combined objective

- The total loss typically used here is the sum of policy and value losses (you
  can also weight them):

  L(\theta) = L_policy(\theta) + L_value(\theta)

- During gradient descent we compute \nabla_\theta L and update weights via an
  optimizer (Adam in the project).

# Intuition for the losses

- Policy loss (cross-entropy) encourages the network to increase probabilities
  (logits) for actions that the MCTS deemed good (large visit counts) and
  decrease them for bad actions.
- Value loss forces the scalar evaluation to align with actual game outcomes.

These two pull the network in complementary directions: the policy teaches the
network good move patterns, the value teaches long-term consequences.

# Numerical stability and practical notes

- Use `log_softmax` rather than computing probabilities directly to avoid
  overflow/underflow.
- When targets `\pi` are derived from small visit counts, they can be noisy;
  increasing the number of MCTS simulations makes \pi a stronger signal but is
  more expensive.
- The policy output size (K) can be large (20k). This makes the final linear
  layer sizeable — consider factorized encodings, smaller action spaces, or
  grouped heads for performance at scale.

# Temperature and softening the target

- Sometimes the target distribution is adjusted using a temperature parameter
  \tau before normalizing:

  \pi_i^{(\tau)} \propto N_i^{1/\tau}

  where N_i are visit counts. Small \tau (e.g., 0.1) sharpens the distribution,
  large \tau (>1) smooths it. During self-play early moves are often sampled
  with higher temperature to encourage exploration.

# Backprop and optimization

- The repo uses Adam (a gradient-based optimizer) to perform updates. Each
  mini-batch computes logits and value predictions for the batch, computes the
  combined loss, backpropagates gradients, and takes an optimizer step.

- Typical training code looks like:

```python
logits, pred_v = net(xb)
logp = F.log_softmax(logits, dim=1)
policy_loss = - (pb * logp).sum(dim=1).mean()
value_loss = F.mse_loss(pred_v.squeeze(-1), vb)
loss = policy_loss + value_loss
loss.backward()
opt.step()
```

# Example usage

```python
from gambitnn.net.model import make_model
import numpy as np

net = make_model(device='cpu')
dummy = np.zeros((13, 8, 8), dtype=np.float32)
logits, value = net(dummy)
print('logits shape:', logits.shape)
print('value shape:', value.shape)
```

# Where the math connects to code

- `policy_logits` correspond to the `z` vector above.
- The softmax of logits gives the network's move probabilities used during
  evaluation and as a baseline for the policy loss.
- The value head's tanh output ensures the projection into [-1,1] consistent
  with game result targets.

Previous: `docs/move_encoding.md` (Step 3)

Next: `docs/6_training.md` (Step 6) — a deep, finished explanation of training and parameters.
