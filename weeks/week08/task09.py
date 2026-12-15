import torch

from dl_lib.vision.alexnet import AlexNet


def main() -> int:
    torch.manual_seed(42)
    model = AlexNet()
    x = torch.randn(2, 3, 64, 64)

    with torch.no_grad():
        model.train()
        train_first = model(x)
        train_second = model(x)

        model.eval()
        eval_first = model(x)
        eval_second = model(x)

    print(f"Train mode: first logits {tuple(train_first.shape)}, second logits {tuple(train_second.shape)}")
    print(f"Train mode: two forward passes identical? {torch.equal(train_first, train_second)}")
    print(f"Eval mode:  first logits {tuple(eval_first.shape)}, second logits {tuple(eval_second.shape)}")
    print(f"Eval mode:  two forward passes identical? {torch.equal(eval_first, eval_second)}")

    return 0
