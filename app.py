import pandas as pd
import numpy as np
import chess
import chess.svg
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import gradio as gr

# --- 1. Load your trained model and encoder ---
# Make sure these files are in your environment
try:
    model = load_model('az_chess_model.h5')
    label_encoder = joblib.load('label_encoder.joblib')
except Exception as e:
    print(f"Error loading model or encoder: {e}")
    print("Please ensure 'az_chess_model.h5' and 'label_encoder.joblib' are present.")
    # We'll exit if the model can't be loaded.
    exit()

# --- 2. Keep your existing helper functions ---
PIECE_TO_CHANNEL = {
    (chess.PAWN, chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1, (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3, (chess.QUEEN, chess.WHITE): 4, (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7, (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9, (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11,
}
CASTLING_TO_CHANNEL = {'K': 12, 'Q': 13, 'k': 14, 'q': 15}
TURN_CHANNEL = 16

def encode_board_cnn(board):
    encoded_board = np.zeros((8, 8, 17), dtype=np.float32)
    for i in range(64):
        piece = board.piece_at(i)
        if piece:
            rank, file = i // 8, i % 8
            channel = PIECE_TO_CHANNEL[(piece.piece_type, piece.color)]
            encoded_board[rank, file, channel] = 1
    castling_fen = board.fen().split(' ')[2]
    for char in castling_fen:
        if char in CASTLING_TO_CHANNEL:
            channel = CASTLING_TO_CHANNEL[char]
            encoded_board[:, :, channel] = 1
    if board.turn == chess.WHITE:
        encoded_board[:, :, TURN_CHANNEL] = 1
    return encoded_board

# --- 3. Create the function that Gradio will call ---
def predict_and_display(fen_string):
    try:
        # Create a board from the user's FEN input
        board = chess.Board(fen_string)
    except ValueError:
        return "Invalid FEN string. Please try again.", "", None

    # Encode the board and add a batch dimension
    encoded_board = np.expand_dims(encode_board_cnn(board), axis=0)
    
    # Get predictions from the model
    policy_probs, value_score = model.predict(encoded_board, verbose=0)
    
    # Decode the best move
    best_move_index = np.argmax(policy_probs[0])
    predicted_move_san = label_encoder.inverse_transform([best_move_index])[0]
    
    # Get the position value
    position_value = value_score[0][0]
    value_text = f"{position_value:.4f} (White > 0, Black < 0)"

    # Make the predicted move on the board to display the new state
    try:
        board.push_san(predicted_move_san)
        # Generate an SVG image of the new board
        board_svg = chess.svg.board(board=board, size=400)
    except chess.IllegalMoveError:
        # Handle cases where the model predicts an illegal move
        predicted_move_san = f"{predicted_move_san} (Illegal Move Predicted!)"
        board_svg = chess.svg.board(board=chess.Board(fen_string), size=400) # Show original board

    return predicted_move_san, value_text, board_svg

# --- 4. Launch the Gradio Interface ---
start_fen = chess.STARTING_FEN
demo = gr.Interface(
    fn=predict_and_display,
    inputs=gr.Textbox(label="Enter Board State (FEN String)", value=start_fen),
    outputs=[
        gr.Textbox(label="Predicted Best Move"),
        gr.Textbox(label="Position Evaluation"),
        gr.HTML(label="Resulting Board Position") # Use HTML component for SVG
    ],
    title="♟️ AI Chess Move Predictor",
    description="Enter a board state in FEN notation. The model will predict the next best move and evaluate the position.",
    allow_flagging="never"
)

# In Kaggle/Colab, share=True creates a public link to your interface
demo.launch(share=True, debug=True)