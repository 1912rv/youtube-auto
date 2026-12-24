#!/usr/bin/env python3
"""
chess_short_pipeline.py

Complete working pipeline for Lichess puzzle Shorts locally in VS Code:
1. Fetches puzzle data from Lichess API
2. Processes moves cleanly regardless of FEN/PGN format
3. Generates neural voiceovers via Edge-TTS & move sound effects via Scipy
4. Composes MP4 video using MoviePy 1.x or 2.x
5. Uploads privately to a selected YouTube channel unless preview/no-upload is set
"""

import asyncio
import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from datetime import datetime, timezone

import chess
import chess.engine
import chess.pgn
import edge_tts
try:
    import moviepy.editor as mp
except ModuleNotFoundError:
    import moviepy as mp
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

def set_clip_duration(clip, duration):
    method = getattr(clip, "with_duration", None) or clip.set_duration
    return method(duration)


def set_clip_start(clip, start_time):
    method = getattr(clip, "with_start", None) or clip.set_start
    return method(start_time)


def set_clip_audio(video_clip, audio_clip):
    method = getattr(video_clip, "with_audio", None) or video_clip.set_audio
    return method(audio_clip)


def scale_audio(audio_clip, volume):
    method = getattr(audio_clip, "with_volume_scaled", None) or audio_clip.volumex
    return method(volume)


# ---------------- CONFIGURATION & LOCAL PATHS ----------------
# Standardized paths for local VS Code execution
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", BASE_DIR / "output"))
QUEUE_DIR = OUTPUT_DIR / "queue"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
QUEUE_DIR.mkdir(parents=True, exist_ok=True)

PUZZLE_HISTORY_FILE = OUTPUT_DIR / "puzzle_history.json"

WIDTH, HEIGHT = 1080, 1920
BOARD_SIZE = 1000
MIN_PUZZLE_SECONDS = 7.0
COUNTDOWN_SECONDS = 7
INTRO_SECONDS = 1.2
MIN_SOLUTION_SECONDS = 4.0
MIN_PUZZLE_RATING = int(os.environ.get("MIN_PUZZLE_RATING", "2000"))
PUZZLE_FETCH_ATTEMPTS = int(os.environ.get("PUZZLE_FETCH_ATTEMPTS", "8"))
ALLOW_DAILY_FALLBACK = os.environ.get("ALLOW_DAILY_FALLBACK", "false").lower() == "true"
FPS = 30
VOICE_NAME = os.environ.get("VOICE_NAME", "en-US-ChristopherNeural")
BACKGROUND_VOLUME = float(os.environ.get("BACKGROUND_VOLUME", "0.35"))
STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "stockfish")
STOCKFISH_DEPTH = int(os.environ.get("STOCKFISH_DEPTH", "14"))
HISTORY_LIMIT = 500

HOOKS = [
    "FIND THE WINNING MOVE",
    "BLACK TO PLAY",
    "CAN YOU SPOT THE SACRIFICE?",
    "ONE MOVE WINS",
    "PAUSE AND SOLVE THIS",
    "FIND THE FORK",
    "WHITE TO PLAY",
    "SPOT THE MATE",
]

PREFERRED_THEMES = ("mate", "fork", "pin", "skewer", "sacrifice", "crushing")


def matches_theme(theme, themes):
    return theme in themes or (
        theme.lower() == "mate"
        and any(value.lower().startswith("mate") for value in themes)
    )


def has_preferred_theme(themes):
    return any(matches_theme(theme, themes) for theme in PREFERRED_THEMES)


def readable_theme(themes):
    """Return a viewer-friendly Lichess theme label."""
    preferred = (*PREFERRED_THEMES, "advancedPawn", "backRankMate")
    source = next(
        (
            value
            for theme in preferred
            for value in themes
            if matches_theme(theme, [value])
        ),
        themes[0] if themes else "tactic",
    )
    return "".join(f" {char.lower()}" if char.isupper() else char for char in source).strip().title()


def load_history():
    try:
        value = json.loads(PUZZLE_HISTORY_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_history(history):
    PUZZLE_HISTORY_FILE.write_text(json.dumps(history[-HISTORY_LIMIT:], indent=2), encoding="utf-8")


def history_ids(history):
    return {
        puzzle_id
        for entry in history
        for puzzle_id in [entry if isinstance(entry, str) else entry.get("puzzle_id")]
        if puzzle_id
    }


def update_puzzle_history(puzzle_id, **updates):
    history = load_history()
    for entry in reversed(history):
        if isinstance(entry, dict) and entry.get("puzzle_id") == puzzle_id:
            entry.update(updates)
            break
    save_history(history)


def choose_hook():
    previous_hook = next(
        (
            entry.get("hook")
            for entry in reversed(load_history())
            if isinstance(entry, dict) and entry.get("hook")
        ),
        None,
    )
    choices = [hook for hook in HOOKS if hook != previous_hook] or HOOKS
    return random.choice(choices)


def move_commentary(board_before, move, san, ply_number):
    piece = board_before.piece_at(move.from_square)
    actor = "White" if board_before.turn == chess.WHITE else "Black"
    if board_before.is_castling(move):
        idea = "castles to bring the king to safety and connect the rooks"
    elif board_before.is_capture(move):
        captured = board_before.piece_at(move.to_square)
        captured_name = chess.piece_name(captured.piece_type) if captured else "a piece"
        idea = f"captures {captured_name}, changing the material balance"
    elif piece and piece.piece_type == chess.PAWN:
        idea = "takes space and improves the position"
    else:
        idea = "improves the piece and keeps the position under control"
    if san.endswith("#"):
        idea = "delivers checkmate"
    elif san.endswith("+"):
        idea = "comes with check and forces a response"
    piece_name = chess.piece_name(piece.piece_type) if piece else "move"
    return f"Move {(ply_number + 1) // 2}. {actor} plays {san}. This {piece_name} {idea}."

# ---------------- MOVIEPY AUDIO DUCKING ----------------
def duck_audio_during_voice(audio_clip, voice_intervals, duck_level=0.28):
    def apply_ducking(get_frame, time_value):
        time_vals = np.atleast_1d(time_value)
        active = np.zeros(time_vals.shape, dtype=bool)
        for start, end in voice_intervals:
            active |= (time_vals >= start) & (time_vals < end)

        factors = np.where(active, duck_level, 1.0)
        frames = get_frame(time_value)

        if np.isscalar(time_value):
            return frames * factors[0]
        return frames * factors[:, np.newaxis]

    transform = getattr(audio_clip, "transform", None) or audio_clip.fl
    return transform(apply_ducking)

# ---------------- AUDIO GENERATORS ----------------
async def generate_edge_tts(text, output_file):
    communicate = edge_tts.Communicate(text, VOICE_NAME)
    await communicate.save(output_file)

def generate_voiceover_file(text, output_file):
    asyncio.run(generate_edge_tts(text, output_file))

def convert_san_to_speech(side_text, san_move):
    if not san_move or san_move == "N/A":
        return f"{side_text}. Can you find the best move in this position?", "Time is up! No solution found."

    san_clean = san_move.replace("+", " check").replace("#", " checkmate")
    piece_map = {"K": "King ", "Q": "Queen ", "R": "Rook ", "B": "Bishop ", "N": "Knight "}

    if san_clean and san_clean[0] in piece_map:
        piece = piece_map[san_clean[0]]
        move_body = san_clean[1:]
        spoken_move = (piece + "takes " + move_body.replace("x", "")) if "x" in move_body else (piece + "to " + move_body)
    else:
        spoken_move = san_clean.replace("x", " takes ") if "x" in san_clean else ("pawn to " + san_clean)

    puzzle_script = f"{side_text}. Can you find the best move in this position?"
    solution_script = f"The move is {spoken_move}."
    return puzzle_script, solution_script

def generate_chess_move_sound(filename="chess_move.wav", sample_rate=44100):
    duration = 0.12
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    envelope = np.exp(-35 * t)
    tone = (0.7 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)) * envelope
    noise = np.random.uniform(-0.1, 0.1, len(t)) * np.exp(-60 * t)
    mix = tone + noise

    max_val = np.max(np.abs(mix))
    if max_val > 0:
        mix = mix / max_val

    audio_int16 = (mix * 32767 * 0.7).astype(np.int16)
    wavfile.write(filename, sample_rate, np.column_stack((audio_int16, audio_int16)))
    return filename

def generate_background_sound(filename="background.wav", sample_rate=44100, duration=20.0):
    sample_count = int(sample_rate * duration)
    time_axis = np.arange(sample_count) / sample_rate
    beat = 96 / 60
    bar = np.floor(time_axis * beat / 4).astype(int) % 4
    roots = np.array((261.63, 196.00, 220.00, 174.61))
    root = roots[bar]
    pad = (
        np.sin(2 * np.pi * root * time_axis)
        + np.sin(2 * np.pi * root * 1.25 * time_axis)
        + np.sin(2 * np.pi * root * 1.5 * time_axis)
        + 0.35 * np.sin(2 * np.pi * root * 2 * time_axis)
    ) / 3.35
    bass = np.sin(2 * np.pi * root * 0.5 * time_axis)
    step = np.floor(time_axis * beat * 2).astype(int) % 8
    melody_intervals = np.array((2.0, 2.5, 3.0, 2.5, 2.25, 2.5, 3.5, 2.5))
    melody = np.sin(2 * np.pi * root * melody_intervals[step] * time_axis)
    pluck_decay = np.exp(-8 * ((time_axis * beat * 2) % 1))
    soft_kick = np.sin(2 * np.pi * 82 * time_axis) * np.exp(-18 * ((time_axis * beat) % 1))
    envelope = np.minimum(1.0, time_axis / 1.5) * np.minimum(1.0, (duration - time_axis) / 1.5)
    pulse = 0.85 + 0.15 * np.sin(2 * np.pi * beat * time_axis)
    mix = (0.032 * pad + 0.018 * bass + 0.009 * melody * pluck_decay + 0.006 * soft_kick) * pulse
    mix *= np.maximum(0, envelope)
    left = mix * (1.0 + 0.035 * np.sin(2 * np.pi * 0.17 * time_axis))
    right = mix * (1.0 - 0.035 * np.sin(2 * np.pi * 0.17 * time_axis))
    audio_int16 = (np.column_stack((left, right)) * 32767).astype(np.int16)
    wavfile.write(filename, sample_rate, audio_int16)
    return filename

# ---------------- LICHESS API CLIENT ----------------
def fetch_puzzle_from_lichess(required_theme=None):
    url = "https://lichess.org/api/puzzle/next"
    headers = {"Accept": "application/json", "User-Agent": "ChessShortsBot/5.0"}
    try:
        history = load_history()
        seen_ids = history_ids(history)
    except (FileNotFoundError, json.JSONDecodeError):
        history, seen_ids = [], set()

    candidates = []
    for attempt in range(PUZZLE_FETCH_ATTEMPTS):
        if attempt > 0:
            time.sleep(1.1)
        response = requests.get(url, headers=headers, params={"fresh": time.time_ns()}, timeout=30)
        if response.status_code == 429:
            break
        response.raise_for_status()

        puzzle_json = response.json()
        puzzle_id = puzzle_json.get("puzzle", {}).get("id")
        rating = puzzle_json.get("puzzle", {}).get("rating", 0)

        themes = puzzle_json.get("puzzle", {}).get("themes", [])
        if (
            puzzle_id
            and puzzle_id not in seen_ids
            and isinstance(rating, int)
            and rating >= MIN_PUZZLE_RATING
            and (not required_theme or matches_theme(required_theme, themes))
        ):
            candidates.append(puzzle_json)
            if required_theme or has_preferred_theme(themes):
                break

    selected = None
    if candidates:
        preferred = [
            puzzle
            for puzzle in candidates
            if has_preferred_theme(puzzle.get("puzzle", {}).get("themes", []))
        ]
        selected = max(preferred or candidates, key=lambda puzzle: puzzle["puzzle"]["rating"])

    if not selected:
        if not ALLOW_DAILY_FALLBACK:
            raise RuntimeError("No new target-rated Lichess puzzle available.")
        fallback = requests.get("https://lichess.org/api/puzzle/daily", headers=headers, timeout=30)
        fallback.raise_for_status()
        selected = fallback.json()
        fallback_puzzle = selected.get("puzzle", {})
        fallback_themes = fallback_puzzle.get("themes", [])
        if (
            not fallback_puzzle.get("id")
            or fallback_puzzle.get("id") in seen_ids
            or not isinstance(fallback_puzzle.get("rating"), int)
            or fallback_puzzle["rating"] < MIN_PUZZLE_RATING
            or (required_theme and not matches_theme(required_theme, fallback_themes))
        ):
            raise RuntimeError("The daily fallback is repeated or does not meet the requested rating/theme.")
        print(f"⚠️ Using Lichess daily puzzle fallback (Rating: {selected.get('puzzle', {}).get('rating')})")

    puzzle_id = selected.get("puzzle", {}).get("id")
    history.append({
        "puzzle_id": puzzle_id,
        "rating": selected.get("puzzle", {}).get("rating"),
        "themes": selected.get("puzzle", {}).get("themes", []),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "rendering",
    })
    save_history(history)
    return selected

def get_board_from_puzzle_json(puzzle_json):
    solution = puzzle_json.get("puzzle", {}).get("solution", [])
    game_data = puzzle_json.get("game", {})
    pgn_text = game_data.get("pgn", "")
    
    # 1. Try setup via PGN mainline
    if pgn_text:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game:
            board = game.board()
            initial_ply = puzzle_json.get("puzzle", {}).get("initialPly", 0)
            moves = list(game.mainline_moves())
            if initial_ply > 0 and len(moves) >= initial_ply:
                for mv in moves[:initial_ply]:
                    board.push(mv)
                return board, solution

    # 2. Fallback to FEN parsing directly
    fen = puzzle_json.get("fen")
    if fen:
        board = chess.Board(fen)
        # Check if the first move in solution is legal. If not, it might be the setup move by opponent.
        if solution:
            first_move = chess.Move.from_uci(solution[0])
            if first_move not in board.legal_moves:
                # Lichess FEN is sometimes 1 ply before the puzzle start; attempt setup move if needed
                pass
        return board, solution

    raise ValueError("Failed to construct chess board state from Lichess JSON API.")


def get_last_opponent_move(puzzle_json):
    """Return the setup move and SAN so it can be shown before the puzzle."""
    puzzle = puzzle_json.get("puzzle", {})
    pgn_text = puzzle_json.get("game", {}).get("pgn", "")
    game = chess.pgn.read_game(io.StringIO(pgn_text)) if pgn_text else None
    moves = list(game.mainline_moves()) if game else []
    initial_ply = puzzle.get("initialPly", 0)
    move_uci = puzzle.get("lastMove")
    if not move_uci and 0 <= initial_ply < len(moves):
        move_uci = moves[initial_ply].uci()
    if not move_uci:
        return None, None

    try:
        move = chess.Move.from_uci(move_uci)
    except ValueError:
        return None, None

    san = move_uci
    if game and 0 <= initial_ply < len(moves):
        previous_board = game.board()
        for prior_move in moves[:initial_ply]:
            previous_board.push(prior_move)
        if move in previous_board.legal_moves:
            san = previous_board.san(move)
    return move, san


def tactical_target_square(board_before, board_after, move):
    """Pick a concrete square threatened by a solution move, when available."""
    if board_before.is_capture(move):
        if board_before.is_en_passant(move):
            return move.to_square - 8 if board_before.turn == chess.WHITE else move.to_square + 8
        return move.to_square

    if board_after.is_check():
        return board_after.king(not board_before.turn)

    attacked = [
        square
        for square, piece in board_after.piece_map().items()
        if piece.color != board_before.turn
        and board_after.attackers(board_before.turn, square)
    ]
    if attacked:
        return max(
            attacked,
            key=lambda square: board_after.piece_at(square).piece_type,
        )
    return None


def build_engine_explanation(board, solution_moves, theme):
    """Return a factual, concise explanation; gracefully falls back without Stockfish."""
    if not solution_moves:
        return f"This is a {theme.lower()} puzzle. Look for forcing checks and captures."
    first_move = chess.Move.from_uci(solution_moves[0])
    san = board.san(first_move) if first_move in board.legal_moves else "the key move"
    explanation_by_theme = {
        "fork": "It attacks two valuable targets at once.",
        "pin": "It pins a valuable piece and limits the opponent's replies.",
        "skewer": "It drives a valuable piece away to expose another target.",
        "sacrifice": "The sacrifice opens a forcing line to the opponent's king.",
        "mate": "The line forces checkmate.",
    }
    explanation = next(
        (line for name, line in explanation_by_theme.items() if name in theme.lower()),
        "It creates a forcing tactical threat.",
    )
    fallback = f"The key is {san}. {explanation}"
    engine_path = STOCKFISH_PATH if os.path.isfile(STOCKFISH_PATH) else shutil.which(STOCKFISH_PATH)
    if not engine_path and os.path.isfile("/usr/games/stockfish"):
        engine_path = "/usr/games/stockfish"
    if not engine_path:
        print("⚠️ Stockfish was not found; using the puzzle theme for the explanation.")
        return fallback
    engine = None
    try:
        engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        info = engine.analyse(board, chess.engine.Limit(depth=STOCKFISH_DEPTH))
        score = info.get("score")
        if not score:
            return fallback
        side_score = score.pov(board.turn)
        if side_score.is_mate():
            mate_in = side_score.mate()
            eval_text = "Stockfish confirms a forced mate."
            if mate_in is not None:
                eval_text = f"Stockfish sees mate in {abs(mate_in)}."
        else:
            pawns = side_score.score()
            eval_text = (
                f"Stockfish evaluates the position at about {abs(pawns) / 100:.1f} pawns "
                f"for {'the side to move' if pawns >= 0 else 'the opponent'}."
            )
        return f"The key is {san}. {explanation} {eval_text}"
    except (OSError, chess.engine.EngineError) as error:
        print(f"⚠️ Stockfish analysis failed; using the puzzle theme: {error}")
        return fallback
    finally:
        if engine:
            engine.quit()


def answer_choices(board, solution_moves):
    """Create three on-screen answer choices containing the actual best move."""
    legal = list(board.legal_moves)
    if not legal:
        return []
    best = chess.Move.from_uci(solution_moves[0]) if solution_moves else legal[0]
    alternatives = [move for move in legal if move != best]
    random.shuffle(alternatives)
    choices = [best] + alternatives[:2]
    random.shuffle(choices)
    return [board.san(move) for move in choices]

# ---------------- RENDER ENGINE ----------------
def get_font(size=48):
    # Cross-platform fallback fonts for local execution (Windows/macOS/Linux)
    system_fonts = [
        "arial.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", 
        "Arial.ttf", "Helvetica.ttf"
    ]
    for font_name in system_fonts:
        try:
            return ImageFont.truetype(font_name, size=size)
        except IOError:
            continue
    return ImageFont.load_default()

def draw_centered_text(draw, text, y, font, width, fill="white", stroke_width=3, stroke_fill="black"):
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    x = (width - text_w) // 2
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)

def fit_text(text, limit=48):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > limit:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines

def generate_board_pil(
    board, arrows=None, size_px=BOARD_SIZE, perspective=None, highlights=None,
    arrow_progress=1.0,
):
    image = Image.new("RGB", (size_px, size_px), "#F0D9B5")
    draw = ImageDraw.Draw(image)
    square_size = size_px // 8
    light_square = "#F0D9B5"
    dark_square = "#B58863"
    piece_font = get_font(int(square_size * 0.75))

    unicode_pieces = {
        "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
        "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
    }
    perspective = board.turn if perspective is None else perspective

    for file_index in range(8):
        for rank_index in range(8):
            x = file_index * square_size if perspective == chess.WHITE else (7 - file_index) * square_size
            y = (7 - rank_index) * square_size if perspective == chess.WHITE else rank_index * square_size
            draw.rectangle(
                (x, y, x + square_size, y + square_size),
                fill=light_square if (file_index + rank_index) % 2 == 0 else dark_square,
            )

    for square, color in (highlights or {}).items():
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        x = file_index * square_size if perspective == chess.WHITE else (7 - file_index) * square_size
        y = (7 - rank_index) * square_size if perspective == chess.WHITE else rank_index * square_size
        draw.rectangle(
            (x + 3, y + 3, x + square_size - 3, y + square_size - 3),
            outline=color,
            width=9,
        )

    for square, piece in board.piece_map().items():
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        x = file_index * square_size if perspective == chess.WHITE else (7 - file_index) * square_size
        y = (7 - rank_index) * square_size if perspective == chess.WHITE else rank_index * square_size

        label = unicode_pieces[piece.symbol()]
        bbox = draw.textbbox((0, 0), label, font=piece_font)
        text_x = x + (square_size - (bbox[2] - bbox[0])) / 2 - bbox[0]
        text_y = y + (square_size - (bbox[3] - bbox[1])) / 2 - bbox[1]
        piece_fill = "#FFFFFF" if piece.color == chess.WHITE else "#000000"
        piece_stroke = "#000000" if piece.color == chess.WHITE else "#FFFFFF"
        draw.text((text_x, text_y), label, font=piece_font, fill=piece_fill, stroke_width=2, stroke_fill=piece_stroke)

    draw.rectangle((0, 0, size_px - 1, size_px - 1), outline="#111111", width=8)

    for arrow in arrows or []:
        sf, sr = chess.square_file(arrow.tail), chess.square_rank(arrow.tail)
        ef, er = chess.square_file(arrow.head), chess.square_rank(arrow.head)
        if perspective == chess.WHITE:
            start = ((sf + 0.5) * square_size, (7 - sr + 0.5) * square_size)
            end = ((ef + 0.5) * square_size, (7 - er + 0.5) * square_size)
        else:
            start = ((7 - sf + 0.5) * square_size, (sr + 0.5) * square_size)
            end = ((7 - ef + 0.5) * square_size, (er + 0.5) * square_size)
        progress = max(0.0, min(1.0, arrow_progress))
        tip = (
            start[0] + (end[0] - start[0]) * progress,
            start[1] + (end[1] - start[1]) * progress,
        )
        color = getattr(arrow, "color", "#00E676")
        draw.line((start, tip), fill=color, width=12)
        if progress >= 0.55:
            angle = math.atan2(tip[1] - start[1], tip[0] - start[0])
            head_length = 28
            left = (
                tip[0] - head_length * math.cos(angle - math.pi / 6),
                tip[1] - head_length * math.sin(angle - math.pi / 6),
            )
            right = (
                tip[0] - head_length * math.cos(angle + math.pi / 6),
                tip[1] - head_length * math.sin(angle + math.pi / 6),
            )
            draw.polygon((tip, left, right), fill=color)

    return image

def create_reel_frame_array(board_pil, hook_text, side_text, footer_text, is_solution=False, countdown=None, info_text=None, caption=None):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (15, 15, 18))
    board_resized = board_pil.resize((BOARD_SIZE, BOARD_SIZE), Image.Resampling.LANCZOS)
    canvas.paste(board_resized, ((WIDTH - BOARD_SIZE) // 2, 440))

    draw = ImageDraw.Draw(canvas)
    draw_centered_text(draw, hook_text, 90, get_font(68), WIDTH, fill="#FFD700")
    draw_centered_text(draw, side_text, 240, get_font(58), WIDTH, fill="#FFFFFF")
    if info_text:
        draw_centered_text(draw, info_text, 315, get_font(28), WIDTH, fill="#A8B3C7")
    draw_centered_text(draw, footer_text, 1550, get_font(54), WIDTH, fill="#00FF7F" if is_solution else "#FFFFFF")

    if countdown is not None:
        draw_centered_text(draw, f"TIME: {countdown}s", 350, get_font(42), WIDTH, fill="#FF6B6B")
        progress = max(0.0, min(1.0, countdown / COUNTDOWN_SECONDS))
        progress_width = int(progress * 760)
        draw.arc((875, 330, 985, 440), -90, -90 + int(360 * progress), fill="#FF6B6B", width=12)
        draw.rounded_rectangle((160, 1740, 920, 1770), radius=15, fill="#333333")
        draw.rounded_rectangle((160, 1740, 160 + progress_width, 1770), radius=15, fill="#FF6B6B")

    if caption:
        caption_font = get_font(30)
        draw.rounded_rectangle((90, 1800, 990, 1890), radius=18, fill="#000000")
        for line_index, line in enumerate(fit_text(caption, limit=48)[:2]):
            draw_centered_text(draw, line, 1808 + line_index * 34, caption_font, WIDTH, fill="#FFFFFF")

    return np.array(canvas)


def upload_video(video_path, title, description, channel, token_file, privacy):
    """Upload the rendered Short to the selected channel with the chosen visibility."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    token_path = Path(token_file) if token_file else BASE_DIR / f"channel{channel}_token.json"
    if not token_path.is_absolute():
        token_path = Path.cwd() / token_path
    if not token_path.is_file():
        raise FileNotFoundError(
            f"YouTube token file '{token_path}' was not found. Create it before uploading."
        )

    credentials = Credentials.from_authorized_user_file(str(token_path))
    if credentials.expired:
        if not credentials.refresh_token:
            raise RuntimeError(f"YouTube token '{token_path}' expired and has no refresh token.")
        credentials.refresh(Request())
        token_path.write_text(credentials.to_json(), encoding="utf-8")
    if not credentials.valid:
        raise RuntimeError(f"YouTube token '{token_path}' is not valid.")

    youtube = build("youtube", "v3", credentials=credentials)
    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": ["chess", "chess puzzle", "chess tactics", "chess shorts"],
            "categoryId": "20",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True),
    )
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"⏳ Upload progress: {int(status.progress() * 100)}%")
    video_id = response.get("id")
    if not video_id:
        raise RuntimeError("YouTube upload completed without returning a video ID.")
    return video_id


# ---------------- PIPELINE RUNNER ----------------
def run_pipeline(args):
    print(f"📁 Saving outputs under: {OUTPUT_DIR}")
    print("🧩 Fetching puzzle from Lichess...")
    puzzle_json = fetch_puzzle_from_lichess(args.theme)
    board, solution_moves = get_board_from_puzzle_json(puzzle_json)
    puzzle_data = puzzle_json.get("puzzle", {})
    puzzle_rating = puzzle_data.get("rating", "unrated")
    puzzle_id = puzzle_data.get("id", "unknown")
    puzzle_themes = puzzle_data.get("themes", [])
    theme = readable_theme(puzzle_themes)
    difficulty = "Expert" if isinstance(puzzle_rating, int) and puzzle_rating >= 2400 else (
        "Advanced" if isinstance(puzzle_rating, int) and puzzle_rating >= 2000 else "Intermediate"
    )
    info_text = f"{theme} | {puzzle_rating} rating | {difficulty}"
    started_at = datetime.now(timezone.utc)
    puzzle_output_dir = OUTPUT_DIR / started_at.strftime("%Y-%m-%d") / puzzle_id
    puzzle_output_dir.mkdir(parents=True, exist_ok=True)
    final_video_path = puzzle_output_dir / f"chess_short_{puzzle_id}.mp4"

    hook = choose_hook()
    side_name = "White to move" if board.turn == chess.WHITE else "Black to move"
    side_text = "WHITE TO MOVE" if board.turn == chess.WHITE else "BLACK TO MOVE"

    puzzle_board_pil = generate_board_pil(board)
    last_move, last_move_san = get_last_opponent_move(puzzle_json)
    intro_board = generate_board_pil(
        board,
        arrows=[type("Arrow", (), {"tail": last_move.from_square, "head": last_move.to_square, "color": "#FFB74D"})()]
        if last_move else None,
        highlights={last_move.to_square: "#FFB74D"} if last_move else None,
    )
    intro_frame = create_reel_frame_array(
        intro_board,
        "OPPONENT'S LAST MOVE",
        side_text,
        footer_text=f"Played {last_move_san}" if last_move_san else "Now find the best move",
        info_text=info_text,
        caption=f"Watch the last move. {hook}.",
    )
    choices = answer_choices(board, solution_moves)
    choices_text = "  ".join(f"{letter}) {move}" for letter, move in zip("ABC", choices))
    engine_explanation = build_engine_explanation(board, solution_moves, theme)

    solution_frames = []
    solution_speech = []
    solution_board = board.copy()
    solution_move_number = 0

    for move_uci in solution_moves or []:
        move = chess.Move.from_uci(move_uci)
        
        # Guard against illegal moves by skipping invalid state transitions
        if move not in solution_board.legal_moves:
            print(f"⚠️ Illegal move {move_uci} encountered for state. Stopping frame capture.")
            break
            
        san = solution_board.san(move)
        is_player_move = solution_board.turn == board.turn
        move_number = solution_board.fullmove_number
        move_side = "WHITE" if solution_board.turn == chess.WHITE else "BLACK"

        before_move = solution_board.copy()
        arrow = type("Arrow", (), {"tail": move.from_square, "head": move.to_square})()
        commentary = move_commentary(solution_board, move, san, (solution_move_number * 2) + 1)
        solution_board.push(move)
        target_square = tactical_target_square(before_move, solution_board, move)
        highlights = {move.from_square: "#29B6F6", move.to_square: "#00E676"}
        if target_square is not None:
            highlights[target_square] = "#FFD54F"

        if is_player_move:
            solution_move_number += 1
            solution_hook = "SOLUTION"
            solution_side = side_text
            _, spoken_line = convert_san_to_speech(side_name, san)
            if solution_move_number == 1:
                explanation_parts = engine_explanation.split(". ")
                if len(explanation_parts) > 1:
                    commentary = explanation_parts[1]
        else:
            solution_hook = "OPPONENT BEST MOVE"
            solution_side = f"{move_side} REPLIES"
            spoken_line = f"The opponent's best move is {san}."

        for arrow_progress in (0.35, 0.7, 1.0):
            solution_frames.append(
                create_reel_frame_array(
                    generate_board_pil(
                        solution_board,
                        arrows=[arrow],
                        perspective=board.turn,
                        highlights=highlights,
                        arrow_progress=arrow_progress,
                    ),
                    solution_hook,
                    solution_side,
                    footer_text=f"Move {move_number}: {san}",
                    is_solution=True,
                    info_text=info_text,
                    caption=commentary,
                )
            )
        solution_speech.append(spoken_line)

    # Sanity check: ensure solution frames list is non-empty
    if not solution_frames:
        print("⚠️ Warning: Empty solution generated. Fallback to base board frame.")
        solution_frames.append(
            create_reel_frame_array(
                puzzle_board_pil,
                "SOLUTION",
                side_text,
                footer_text="Checkmate!",
                is_solution=True,
                info_text=info_text,
                caption="Solution move calculation completed.",
            )
        )

    preview_mode = args.preview
    if preview_mode and solution_frames:
        Image.fromarray(solution_frames[-1]).save(puzzle_output_dir / "preview_frame.jpg", quality=95)

    last_move_intro = (
        f"The opponent just played {last_move_san}. " if last_move_san else ""
    )
    p_script = (
        f"{last_move_intro}{hook}. {side_name}. "
        f"You have {COUNTDOWN_SECONDS} seconds. Pause now and choose your move."
    )
    s_script = " ".join(solution_speech) if solution_speech else "Solution complete."
    s_script = f"{s_script} {engine_explanation}"

    temp_p_audio = str(puzzle_output_dir / "temp_p.mp3")
    temp_s_audio = str(puzzle_output_dir / "temp_s.mp3")
    chess_sfx = generate_chess_move_sound(str(puzzle_output_dir / "chess_move.wav"))
    background_file = puzzle_output_dir / "background.wav"

    print("🎙️ Generating Neural Voiceovers...")
    generate_voiceover_file(p_script, temp_p_audio)
    generate_voiceover_file(s_script, temp_s_audio)

    raw_v1 = mp.AudioFileClip(temp_p_audio)
    raw_v2 = mp.AudioFileClip(temp_s_audio)
    raw_sfx = mp.AudioFileClip(chess_sfx)
    raw_background = None
    v1 = v2 = sfx = background = clip1 = clip2 = final_video = None

    try:
        v1 = set_clip_start(raw_v1, 0.2)
        countdown_end = INTRO_SECONDS + COUNTDOWN_SECONDS
        puzzle_duration = max(countdown_end, 0.2 + v1.duration + 0.4)
        solution_duration = max(
            MIN_SOLUTION_SECONDS,
            raw_v2.duration + 0.4,
            len(solution_frames) * 0.2,
        )
        v2 = set_clip_start(raw_v2, puzzle_duration + 0.2)
        sfx = set_clip_start(raw_sfx, puzzle_duration)
        background_audio = generate_background_sound(
            str(background_file),
            duration=puzzle_duration + solution_duration + 0.5,
        )
        raw_background = mp.AudioFileClip(background_audio)

        voice_intervals = [
            (0.2, min(puzzle_duration, 0.2 + raw_v1.duration)),
            (puzzle_duration + 0.2, min(puzzle_duration + solution_duration, puzzle_duration + 0.2 + raw_v2.duration)),
        ]
        background = duck_audio_during_voice(scale_audio(raw_background, BACKGROUND_VOLUME), voice_intervals)

        puzzle_clips = [
            set_clip_duration(mp.ImageClip(intro_frame), INTRO_SECONDS)
        ]
        for countdown in range(COUNTDOWN_SECONDS, 0, -1):
            frame_caption = "Pause now and lock in your move!" if countdown == 1 else p_script
            puzzle_frame = create_reel_frame_array(
                puzzle_board_pil,
                hook,
                side_text,
                footer_text=choices_text or "Find the move!",
                countdown=countdown,
                info_text=info_text,
                caption=frame_caption,
            )
            puzzle_clips.append(set_clip_duration(mp.ImageClip(puzzle_frame), 1.0))
        countdown_hold = puzzle_duration - countdown_end
        if countdown_hold > 0:
            timeout_frame = create_reel_frame_array(
                puzzle_board_pil,
                hook,
                side_text,
                footer_text="PAUSE NOW",
                countdown=0,
                info_text=info_text,
                caption="Lock in your move before the solution.",
            )
            puzzle_clips.append(set_clip_duration(mp.ImageClip(timeout_frame), countdown_hold))

        clip1 = mp.concatenate_videoclips(puzzle_clips, method="compose")
        solution_frame_duration = solution_duration / max(1, len(solution_frames))
        solution_clips = [
            set_clip_duration(mp.ImageClip(frame), solution_frame_duration)
            for frame in solution_frames
        ]
        clip2 = mp.concatenate_videoclips(solution_clips, method="compose")
        final_video = mp.concatenate_videoclips([clip1, clip2], method="compose")
        final_video = set_clip_audio(
            final_video,
            mp.CompositeAudioClip([background, v1, v2, sfx]),
        )

        print(f"🎬 Rendering Video to {final_video_path}...")
        final_video.write_videofile(
            str(final_video_path),
            fps=FPS,
            codec="libx264",
            audio_codec="aac",
            audio_fps=44100,
            bitrate="8M",
            preset="medium",
            ffmpeg_params=["-crf", "18"],
            logger=None,
        )
        print(f"✨ Rendering finished! Video created at: {final_video_path}")

    finally:
        for clip in [
            final_video, clip1, clip2, v1, v2, sfx, background,
            raw_v1, raw_v2, raw_sfx, raw_background,
        ]:
            if clip is not None:
                clip.close()
        for temporary_file in (temp_p_audio, temp_s_audio, chess_sfx, str(background_file)):
            if os.path.exists(temporary_file):
                os.remove(temporary_file)

    title_templates = (
        "Find the {theme} in this {rating}-rated chess puzzle #Shorts",
        "Can you solve this {rating}-rated {theme}? #Shorts",
        "{side} to move: spot the {theme} | Chess puzzle #Shorts",
    )
    title = random.choice(title_templates).format(
        theme=theme.lower(),
        rating=puzzle_rating,
        side="White" if board.turn == chess.WHITE else "Black",
    )
    title = f"{title} [{str(puzzle_id)[:6]}]"[:100]
    puzzle_url = f"https://lichess.org/training/{puzzle_id}"
    description = (
        f"{theme} chess puzzle rated {puzzle_rating}. "
        f"Can you find the winning move?\nPuzzle: {puzzle_url}\n\n#chess #chesstactics #shorts"
    )
    metadata = {
        "puzzle_id": puzzle_id,
        "rating": puzzle_rating,
        "themes": puzzle_themes,
        "theme": theme,
        "difficulty": difficulty,
        "lichess_url": puzzle_url,
        "title": title,
        "hook": hook,
        "description": description,
        "video_path": str(final_video_path),
        "created_at": started_at.isoformat(),
        "upload_date": None,
        "upload_link": None,
        "status": "rendered",
    }
    metadata_path = puzzle_output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    update_puzzle_history(
        puzzle_id,
        status="rendered",
        video_path=str(final_video_path),
        hook=hook,
    )

    if preview_mode or args.no_upload:
        print(f"✅ Video generated locally; upload skipped: {final_video_path}")
        return

    print(f"🔐 Uploading to Channel {args.channel} as {args.privacy}...")
    video_id = upload_video(
        final_video_path,
        title,
        description,
        args.channel,
        args.token,
        args.privacy,
    )
    upload_link = f"https://www.youtube.com/watch?v={video_id}"
    uploaded_at = datetime.now(timezone.utc).isoformat()
    metadata.update(
        status="uploaded",
        youtube_video_id=video_id,
        upload_link=upload_link,
        upload_date=uploaded_at,
        channel=args.channel,
        privacy=args.privacy,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    update_puzzle_history(
        puzzle_id,
        status="uploaded",
        upload_link=upload_link,
        upload_date=uploaded_at,
        channel=args.channel,
        video_path=str(final_video_path),
    )
    print(f"✅ Uploaded: {upload_link}")

def parse_args():
    parser = argparse.ArgumentParser(description="Create an original Lichess chess-puzzle Short.")
    parser.add_argument("--preview", action="store_true", help="Render locally and save a preview frame; never upload.")
    parser.add_argument("--no-upload", action="store_true", help="Render and save the video without uploading.")
    parser.add_argument("--channel", choices=["1", "2"], default="1", help="YouTube channel token to use when uploading.")
    parser.add_argument("--token", help="Explicit OAuth token JSON path; overrides --channel.")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private", help="Upload visibility (default: private).")
    parser.add_argument("--rating", type=int, help="Minimum Lichess puzzle rating.")
    parser.add_argument("--theme", help="Require a Lichess theme such as fork, pin, mate, or sacrifice.")
    parser.add_argument("--countdown", type=int, choices=range(4, 11), default=7, help="Challenge countdown in seconds (4-10).")
    parser.add_argument("--allow-daily-fallback", action="store_true", help="Use Lichess daily puzzle only if no new matching puzzle is found.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.rating is not None:
        if args.rating < 1:
            raise SystemExit("--rating must be a positive number.")
        MIN_PUZZLE_RATING = args.rating
    COUNTDOWN_SECONDS = args.countdown
    MIN_PUZZLE_SECONDS = float(COUNTDOWN_SECONDS)
    if args.allow_daily_fallback:
        ALLOW_DAILY_FALLBACK = True
    run_pipeline(args)
