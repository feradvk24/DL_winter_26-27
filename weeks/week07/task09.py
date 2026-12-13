import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.dropout import Dropout
from dl_lib.nn.normalization import BatchNorm1d, LayerNorm
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizers import SGD
from weeks.week07.affine import Affine


def main() -> int:
    data_generator = torch.Generator().manual_seed(42)
    weight_generator = torch.Generator().manual_seed(24)

    true_weights = torch.randn(10, 1, generator=weight_generator)

    x_train = torch.randn(20, 10, generator=data_generator)
    train_noise = 0.1 * torch.randn(20, 1, generator=data_generator)
    y_train = x_train @ true_weights + train_noise

    x_test = torch.randn(200, 10, generator=data_generator)
    test_noise = 0.1 * torch.randn(200, 1, generator=data_generator)
    y_test = x_test @ true_weights + test_noise

    models = {}

    torch.manual_seed(44)
    models["plain MLP"] = Sequential(
        Affine(10, 64),
        Tanh(),
        Affine(64, 64),
        Tanh(),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["+Dropout"] = Sequential(
        Affine(10, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["+BatchNorm1d"] = Sequential(
        Affine(10, 64),
        BatchNorm1d(64),
        Tanh(),
        Affine(64, 64),
        BatchNorm1d(64),
        Tanh(),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["+LayerNorm"] = Sequential(
        Affine(10, 64),
        LayerNorm(64),
        Tanh(),
        Affine(64, 64),
        LayerNorm(64),
        Tanh(),
        Affine(64, 1),
    )
    torch.manual_seed(44)
    models["+LayerNorm+Dropout"] = Sequential(
        Affine(10, 64),
        LayerNorm(64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        LayerNorm(64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["+BatchNorm1d+Dropout"] = Sequential(
        Affine(10, 64),
        BatchNorm1d(64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        BatchNorm1d(64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["deeper plain MLP"] = Sequential(
        Affine(10, 64),
        Tanh(),
        Affine(64, 64),
        Tanh(),
        Affine(64, 64),
        Tanh(),
        Affine(64, 64),
        Tanh(),
        Affine(64, 1),
    )

    torch.manual_seed(44)
    models["deeper MLP+Dropout"] = Sequential(
        Affine(10, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 1),
    )

    scores = {}

    for name, model in models.items():
        optimizer = SGD(model.parameters(), lr=0.01)

        model.train()

        for epoch in range(300):
            optimizer.zero_grad()

            predictions = model(x_train)
            loss = ((predictions - y_train) ** 2).mean()

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            predictions = model(x_test)

            model_error = ((y_test - predictions) ** 2).sum()
            mean_predictor_error = ((y_test - y_test.mean()) ** 2).sum()

            r2 = 1 - model_error / mean_predictor_error

        scores[name] = r2.item()

    print(f"{'model':<20} {'test r2':>9}")
    print(f"{'baseline':<20} {0.0:>9.4f}")

    for name, score in scores.items():
        print(f"{name:<20} {score:>9.4f}")

    all_scores = {"baseline": 0.0, **scores}
    best_name = max(all_scores, key=lambda name: all_scores[name])

    print(f"Best model: {best_name} (test r2 = {all_scores[best_name]:.4f})")

    return 0
