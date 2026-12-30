import math
import torch
from src.value import Value


def check(name, var_names, ours, theirs):
    """Compare our Values' grads against torch tensors' grads, one line per variable."""
    print(name)
    for var, v, t in zip(var_names, ours, theirs):
        ok = math.isclose(v.grad, t.grad.item(), rel_tol=1e-6, abs_tol=1e-9)
        status = "ok  " if ok else "FAIL"
        print(f"  {status} grad of {var}: ours={v.grad:.6f} torch={t.grad.item():.6f}")


def check_value(name, ours, theirs):
    """Compare our Value's data against a torch tensor's value."""
    ok = math.isclose(ours.data, theirs.item(), rel_tol=1e-6, abs_tol=1e-9)
    status = "ok  " if ok else "FAIL"
    print(name)
    print(f"  {status} value: ours={ours.data:.6f} torch={theirs.item():.6f}")


def backward(out):
    out.grad = 1.0
    out.backpropagate()


def t(x):
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


def test_node_used_twice():
    x = Value(3.0)
    h = x * Value(2.0)
    out = h * h
    backward(out)

    tx = t(3.0)
    th = tx * 2.0
    tout = th * th
    tout.backward()

    check("node used twice h * h", "x", [x], [tx])


def test_add():
    x = Value(3.0)
    h = x * Value(2.0)
    out = h + h
    backward(out)

    tx = t(3.0)
    th = tx * 2.0
    tout = th + th
    tout.backward()

    check("node used twice h + h", "x", [x], [tx])


def test_sub():
    a, b = Value(5.0), Value(2.0)
    backward(a - b)

    ta, tb = t(5.0), t(2.0)
    (ta - tb).backward()

    check("a - b", "ab", [a, b], [ta, tb])


def test_double_node_sub():
    x = Value(3.0)
    h = x * Value(2.0)
    out = h - h
    backward(out)

    tx = t(3.0)
    th = tx * 2.0
    tout = th - th
    tout.backward()

    check("node used twice h - h", "x", [x], [tx])


def test_self_sub_plus_self():
    # h - h must not wipe out the gradient h gets from its other parent (+ h)
    x = Value(3.0)
    h = x * Value(2.0)
    out = (h - h) + h
    backward(out)

    tx = t(3.0)
    th = tx * 2.0
    tout = (th - th) + th
    tout.backward()

    check("(h - h) + h", "x", [x], [tx])


def test_rsub():
    x = Value(2.0)
    backward(5.0 - x)

    tx = t(2.0)
    (5.0 - tx).backward()

    check("5 - x", "x", [x], [tx])


def test_rsub_value():
    out = 5.0 - Value(2.0)
    tout = 5.0 - t(2.0)

    check_value("5 - x (value)", out, tout)


def test_two_parents():
    # h feeds into both a and b, so its gradient must be collected from both
    # before being passed down to x
    x = Value(3.0)
    h = x * Value(2.0)
    a = h * Value(2.0)
    b = h * Value(3.0)
    out = a + b
    backward(out)

    tx = t(3.0)
    th = tx * 2.0
    ta = th * 2.0
    tb = th * 3.0
    tout = ta + tb
    tout.backward()

    check("node with two parents (h*2 + h*3)", "x", [x], [tx])


def test_uneven_depth():
    # h is used directly by out AND inside g = h*3, so it sits at two
    # different distances from out. Both operand orders must give the same grad.
    x = Value(3.0)
    h = x * Value(2.0)
    g = h * Value(3.0)
    backward(h + g)

    tx = t(3.0)
    th = tx * 2.0
    tg = th * 3.0
    (th + tg).backward()

    check("uneven depth (h + h*3)", "x", [x], [tx])

    x = Value(3.0)
    h = x * Value(2.0)
    g = h * Value(3.0)
    backward(g + h)

    tx = t(3.0)
    th = tx * 2.0
    tg = th * 3.0
    (tg + th).backward()

    check("uneven depth (h*3 + h)", "x", [x], [tx])


def test_div():
    a, b = Value(6.0), Value(2.0)
    backward(a / b)

    ta, tb = t(6.0), t(2.0)
    (ta / tb).backward()

    check("a / b", "ab", [a, b], [ta, tb])


def test_rdiv():
    x = Value(2.0)
    backward(10.0 / x)

    tx = t(2.0)
    (10.0 / tx).backward()

    check("10 / x", "x", [x], [tx])


def test_pow_tanh():
    x = Value(0.5)
    backward((x**3).tanh())

    tx = t(0.5)
    (tx**3).tanh().backward()

    check("tanh(x**3)", "x", [x], [tx])


def test_mixed_expression():
    a, b, c = Value(2.0), Value(-3.0), Value(0.5)
    out = ((a * b + c) ** 2 - a / c).tanh() * b
    backward(out)

    ta, tb, tc = t(2.0), t(-3.0), t(0.5)
    tout = ((ta * tb + tc) ** 2 - ta / tc).tanh() * tb
    tout.backward()

    check("mixed expression", "abc", [a, b, c], [ta, tb, tc])


if __name__ == "__main__":
    test_node_used_twice()
    test_add()
    test_sub()
    test_double_node_sub()
    test_self_sub_plus_self()
    test_rsub()
    test_rsub_value()
    test_two_parents()
    test_uneven_depth()
    test_div()
    test_rdiv()
    test_pow_tanh()
    test_mixed_expression()
