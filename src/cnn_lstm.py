"""Phase 4: CNN-LSTM (Conv1D -> LSTM), tuned exactly like the LSTM in src/lstm.py.

Same windows, scalers, grid (window, units, learning rate, dropout), early stopping and
seed. The Conv1D layer (32 filters, kernel 3, ReLU) is fixed, so the comparison with the
plain LSTM only changes one thing: the convolution in front.

    python -m src.cnn_lstm
"""
from src.lstm import build_cnn_lstm, run


def main(grid=True):
    return run(build_cnn_lstm, "cnn_lstm", "CNN-LSTM", grid)


if __name__ == "__main__":
    main()
