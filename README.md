# micrograd

This is my implementation of micrograd, following Andrej Karpathy's [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0), the first lecture of his [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) course. All credit for the idea and the design goes to him. His original version is at [karpathy/micrograd](https://github.com/karpathy/micrograd).

My goal was to understand neural networks from the ground up, so I hand-coded everything here except `src/tests.py`.

## What's in each file

### `src/value.py`

The `Value` class holds a single scalar, its gradient, and the `Value`s it was computed from.

- **Math operations:** addition, subtraction, multiplication, division and powers (with a constant exponent), plus one squashing function, `tanh`.
- **Backpropagation:** each operation knows its local derivative. `backpropagate()` uses the chain rule to work out the gradient of the final output with respect to every `Value` that went into it.
- **`draw()`:** uses Graphviz to show how a `Value` came to be as the result of a mathematical expression, with the data and gradient at every node.

### `src/nn.py`

A small neural network built on top of `Value`:

- **`Neuron`:** takes a weighted sum of its inputs, adds a bias and squashes the result:

  $$o = \tanh\left(\sum_{i=1}^{n} w_i x_i + b\right)$$

- **`Layer`:** `nouts` neurons that all see the same inputs.
- **`MLP`:** multiple layers, where the outputs of one become the inputs of the next.

### `NN.ipynb`

A simple training run to see all of this in action. It trains an MLP with 3 inputs and layers of 4, 4 and 1 neurons on four made-up examples, using mean squared error and gradient descent. After 1,000 steps at a learning rate of 0.01, the loss typically ends up below 0.01. The exact number changes from run to run because the weights start at random values.

### `src/tests.py`

Compares my gradients against PyTorch's for a range of expressions, including the ones that broke my earlier attempts at backpropagation.

## Running it

You need Python 3, the [Graphviz](https://graphviz.org/download/) system package (for `draw()`), and:

```bash
pip install graphviz torch notebook
```

Then, from the root of the repo:

```bash
python -m src.tests     # compare gradients against PyTorch
jupyter notebook NN.ipynb
```

## Lessons learned

The major thing I learned while working on this smol project is how tricky it can be to debug issues internal to a neural network. My `Value` class had quite a few bugs, but the training still ran fine! The weights were still being adjusted and the loss still went down, I think because the wrong gradients were somehow still pointing in a good enough direction. Which was crazy! A falling loss doesn't prove that the gradients are correct, and that is why comparing them against a robust library like PyTorch was so useful.

Here are the obstacles I ran into along the way:

**1. Forgetting to zero the gradients.** I made the classic mistake of not resetting the gradients between backpropagations, so they kept piling up from one step to the next. Andrej makes the same mistake in his video, so I was in good company.

**2. Backpropagating with plain DFS.** I started at the output node and recursively ran backpropagation on each of its children. If a node was used twice, it was visited twice, and it passed its gradient down twice. `test_node_used_twice` (`h * h`) and `test_add` (`h + h`) catch this: the gradient of `x` comes out at double the correct value.

I tried to fix it by keeping track of the nodes I had already visited, but that broke `test_two_parents`. There, `h` feeds into both `a` and `b`. DFS went down through `a` first, so `h` passed its gradient on to `x` before `b` had contributed its share. By the time `b` added it, `h` was already marked as visited, and that share never reached `x`.

**3. Switching to BFS.** Next I tried going level by level, assuming that all of a node's parents would be done before the node itself. `test_uneven_depth` showed that this isn't always true. In `out = h + g`, where `g = h * 3`, `h` is a direct child of `out` but also a child of `g`. BFS can reach `h` before `g`, so `h` passes on its gradient before `g` has added to it. What makes this one sneaky is that `g + h` happens to give the right answer, while `h + g` doesn't.

**4. Topological sort.** This is what finally worked, and it's also what Andrej uses. It lines up the graph so that every node comes after the nodes it was computed from, with the edges all pointing from left to right. Walking that order backwards from the output means a node only passes its gradient down once all of its parents have added theirs.
