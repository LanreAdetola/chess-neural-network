import sys
import json
import numpy as np
import chess
import tensorflow as tf
from tensorflow import keras

load_model = keras.models.load_model

# =============================
# Configuration
# =============================
MODEL_PATH = "models/policy_model.keras"
MOVE_MAP_PATH = "models/move_to_int.json"

# =============================
# Load model and move mapping
# =============================
model = load_model(MODEL_PATH)

with open(MOVE_MAP_PATH, "r") as f:
    move_to_int = json.load(f)

int_to_move = {v: k for k, v in move_to_int.items()}

# =============================
# Board encoding
# =============================
def board_to_matrix(board: chess.Board):
    matrix = np.zeros((8, 8, 12), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row = square // 8
        col = square % 8
        channel = (piece.piece_type - 1) + (0 if piece.color else 6)
        matrix[row, col, channel] = 1.0
    return matrix

# =============================
# Neural network helpers
# =============================
def predict_policy(board: chess.Board):
    x = board_to_matrix(board)[None, ...]
    return model.predict(x, verbose=0)[0]

def predict_best_move(board: chess.Board):
    policy = predict_policy(board)
    legal_moves = list(board.legal_moves)

    best_move = None
    best_score = -1e9

    for move in legal_moves:
        uci = move.uci()
        if uci in move_to_int:
            score = policy[move_to_int[uci]]
            if score > best_score:
                best_score = score
                best_move = move

    return best_move if best_move else legal_moves[0]

def evaluate_position(board: chess.Board):
    policy = predict_policy(board)
    return float(np.max(policy))

# =============================
# 1-Ply Lookahead Search
# =============================
def predict_best_move_1ply(board: chess.Board):
    best_move = None
    best_score = -1e9

    for move in board.legal_moves:
        board.push(move)

        if not board.is_game_over():
            opponent_move = predict_best_move(board)
            board.push(opponent_move)
            score = evaluate_position(board)
            board.pop()
        else:
            score = evaluate_position(board)

        board.pop()

        if score > best_score:
            best_score = score
            best_move = move

    return best_move

# =============================
# UCI Engine Loop
# =============================
def main():
    board = chess.Board()

    # ---- REQUIRED UCI HANDSHAKE ----
    print("id name NNChessBot")
    print("id author YourName")
    print("option name Move Overhead type spin default 0 min 0 max 5000")
    print("uciok")
    sys.stdout.flush()

    while True:
        command = sys.stdin.readline().strip()

        if command == "uci":
            print("id name NNChessBot")
            print("id author YourName")
            print("option name Move Overhead type spin default 0 min 0 max 5000")
            print("uciok")

        elif command == "isready":
            print("readyok")

        elif command.startswith("setoption"):
            # Lichess sends Move Overhead, Threads, etc.
            # We safely ignore all options
            pass

        elif command.startswith("position"):
            board.reset()
            parts = command.split()
            if "moves" in parts:
                move_index = parts.index("moves") + 1
                for move in parts[move_index:]:
                    board.push_uci(move)

        elif command.startswith("go"):
            move = predict_best_move_1ply(board)
            print(f"bestmove {move.uci()}")

        elif command == "quit":
            break

        sys.stdout.flush()

if __name__ == "__main__":
    main()
