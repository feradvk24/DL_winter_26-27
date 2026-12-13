from dl_lib.nn.activations import Tanh
from dl_lib.nn.sequential import Sequential


def main() -> int:
    inner = Sequential(Tanh())
    outer = Sequential(inner)

    print(
        f"Before eval: outer.training = {outer.training}, "
        f"inner.training = {inner.training}"
    )

    outer.eval()
    print(
        f"After eval: outer.training = {outer.training}, "
        f"inner.training = {inner.training}"
    )

    outer.train()
    print(
        f"After train: outer.training = {outer.training}, "
        f"inner.training = {inner.training}"
    )

    return 0
