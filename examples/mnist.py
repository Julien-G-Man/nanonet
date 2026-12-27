import sys
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanonet import MLP

def main():
    X, y = fetch_openml(
        name='mnist_784', version=1, return_X_y=True, as_frame=False
    )

    X = X / 255.0
    y = y.astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    model = MLP(n_in=784, n_hidden=128, n_out=10)
    model.train(X_train, y_train, epochs=5, lr=0.01, on_step=show)
    
    predictions = model.predict(X_test[:10])
    
    for i in range(10):
        print(f"""Predicted: {predictions[i]} 
              | true: {y_test[i]} 
              | {'ok' if predictions[i] == y_test[i] else 'x'}""")
    
    acc = (model.predict(X_test) == y_test).mean()
    print(f"\nTest accuracy: {acc*100:.1f}%")
    plot_loss_curve(model.loss_history)


def plot_loss_curve(loss_history):
    img_dir = Path(__file__).resolve().parents[1] / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.xlabel("step")
    plt.ylabel("loss - cross entropy")
    plt.title("nanonet training curve (MNIST)")
    plt.savefig(img_dir / "mnist_loss.png")
    plt.grid(True)
    plt.show()

def show(epoch, step, loss):
    if step % 50 == 0:
        print(f"epoch {epoch} step {step} loss {loss:.3f}")


if __name__ == "__main__":
    main()