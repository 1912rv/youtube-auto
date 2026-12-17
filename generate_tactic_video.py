#!/usr/bin/env python3
"""
Generate a verified 9:16 chess-tactics video.

The default source is Magnus Carlsen's latest available game in Chess.com's
December 2026 archive:
https://www.chess.com/game/live/188658313566

python generate_tactic_video.py
python generate_tactic_video.py --preview
python generate_tactic_video.py --output magnus_tactic.mp4
"""

import argparse
import asyncio
import math
import os
import sys
import tempfile
from pathlib import Path

import chess
import edge_tts
import imageio_ffmpeg
import moviepy as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH = 1080
HEIGHT = 1920
FPS = 30
BOARD_SIZE = 900
BOARD_X = (WIDTH - BOARD_SIZE) // 2
BOARD_Y = 430
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", Path.cwd() / "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ASSET_DIR = Path(__file__).resolve().parent / "piece_assets"

START_FEN = "4r3/1r1qP3/4RQ1p/k2p4/ppnP2P1/8/7K/1R2B3 w - - 2 52"
SOURCE_URL = "https://www.chess.com/game/live/188658313566"
MOVE_LINE_UCI = ["e6a6", "a5b5", "b1b4"]

VOICE_NAME = os.environ.get("VOICE_NAME", "en-US-ChristopherNeural")


def get_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        box = draw.textbbox((0, 0), test, font=font)
        if box[2] - box[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_centered(draw, text, y, font, fill):
    box = draw.textbbox((0, 0), text, font=font)
    x = (WIDTH - (box[2] - box[0])) // 2
    draw.text((x, y), text, font=font, fill=fill)


def square_to_xy(square, board_size=BOARD_SIZE, board_x=BOARD_X, board_y=BOARD_Y):
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)
    square_size = board_size // 8
    x = board_x + file_index * square_size
    y = board_y + (7 - rank_index) * square_size
    return x, y, square_size


def draw_highlight(draw, square, color, board_size=BOARD_SIZE):
    x, y, size = square_to_xy(square, board_size)
    draw.rounded_rectangle(
        (x + 8, y + 8, x + size - 8, y + size - 8),
        radius=18,
        fill=(*color, 110),
        outline=color,
        width=7,
    )


def draw_arrow(draw, tail, head, color):
    tx, ty, size = square_to_xy(tail)
    hx, hy, _ = square_to_xy(head)
    tail_center = (tx + size // 2, ty + size // 2)
    head_center = (hx + size // 2, hy + size // 2)
    dx = head_center[0] - tail_center[0]
    dy = head_center[1] - tail_center[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return

    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    inset = size * 0.18
    line_end = (
        head_center[0] - ux * inset,
        head_center[1] - uy * inset,
    )
    draw.line((tail_center, line_end), fill=color, width=18)

    tip = head_center
    base = (tip[0] - ux * size * 0.30, tip[1] - uy * size * 0.30)
    left = (base[0] + px * size * 0.18, base[1] + py * size * 0.18)
    right = (base[0] - px * size * 0.18, base[1] - py * size * 0.18)
    draw.polygon([tip, left, right], fill=color)


def piece_asset(piece):
    color = "w" if piece.color == chess.WHITE else "b"
    name = f"{color}{piece.symbol().upper()}.png"
    return ASSET_DIR / name


def render_board(board, highlights=None, arrows=None, footer=None):
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (9, 18, 38, 255))
    draw = ImageDraw.Draw(canvas)

    # Subtle midnight-navy glow.
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse((80, 200, 1000, 1200), fill=(42, 105, 180, 36))
    canvas = Image.alpha_composite(canvas, glow)

    draw = ImageDraw.Draw(canvas)
    square_size = BOARD_SIZE // 8
    light = (139, 155, 174, 255)
    dark = (72, 91, 112, 255)

    for rank_index in range(8):
        for file_index in range(8):
            x = BOARD_X + file_index * square_size
            y = BOARD_Y + (7 - rank_index) * square_size
            square = chess.square(file_index, rank_index)
            color = light if (file_index + rank_index) % 2 == 0 else dark
            draw.rectangle((x, y, x + square_size, y + square_size), fill=color)
            if highlights and square in highlights:
                draw_highlight(draw, square, (74, 196, 255))

    for square, piece in board.piece_map().items():
        path = piece_asset(piece)
        if not path.exists():
            continue
        piece_image = Image.open(path).convert("RGBA")
        piece_image = piece_image.resize((square_size, square_size), Image.Resampling.LANCZOS)
        x, y, _ = square_to_xy(square)
        canvas.paste(piece_image, (x, y), piece_image)

    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (BOARD_X - 3, BOARD_Y - 3, BOARD_X + BOARD_SIZE + 3, BOARD_Y + BOARD_SIZE + 3),
        outline=(157, 181, 205, 255),
        width=6,
    )

    for arrow in arrows or []:
        draw_arrow(draw, arrow[0], arrow[1], arrow[2])

    if footer:
        label, headline = footer
        draw.rounded_rectangle((110, 130, 970, 365), radius=30, fill=(15, 31, 58, 245))
        label_font = get_font(29)
        draw_centered(draw, label.upper(), 165, label_font, (126, 194, 255, 255))
        headline_font = get_font(62, bold=True)
        headline_lines = wrap_text(draw, headline, headline_font, 790)
        y = 220
        for line in headline_lines[:2]:
            draw_centered(draw, line, y, headline_font, (255, 255, 255, 255))
            y += 76

    return canvas.convert("RGB")


def add_bottom_panel(canvas, move_text, caption):
    panel = canvas.copy().convert("RGBA")
    draw = ImageDraw.Draw(panel)
    draw.rounded_rectangle((90, 1380, 990, 1745), radius=34, fill=(17, 39, 73, 248), outline=(63, 105, 154, 255), width=3)

    if move_text:
        move_font = get_font(38)
        move_box = draw.textbbox((0, 0), move_text, font=move_font)
        move_x = (WIDTH - (move_box[2] - move_box[0])) // 2
        draw.text((move_x, 1425), move_text, font=move_font, fill=(255, 196, 92, 255))

    caption_font = get_font(36)
    lines = wrap_text(draw, caption, caption_font, 820)
    y = 1510
    for line in lines[:3]:
        draw_centered(draw, line, y, caption_font, (240, 246, 255, 255))
        y += 58

    return panel.convert("RGB")


def validate_line(start_fen, uci_moves):
    board = chess.Board(start_fen)
    validated = []
    for uci in uci_moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move in source line: {uci} at {board.fen()}")
        san = board.san(move)
        validated.append((move, san))
        board.push(move)
    return validated


def render_beat(board, label, headline, move_text, caption, highlights=None, arrows=None):
    frame = render_board(board, highlights=highlights, arrows=arrows, footer=(label, headline))
    return add_bottom_panel(frame, move_text, caption)


async def synthesize_voice(text, output_path):
    communicate = edge_tts.Communicate(text, VOICE_NAME)
    await communicate.save(str(output_path))


def make_voiceover(text, output_path):
    asyncio.run(synthesize_voice(text, output_path))


def build_frames(output_dir):
    board = chess.Board(START_FEN)
    validated = validate_line(START_FEN, MOVE_LINE_UCI)
    frames = []
    actual_move, actual_san = validated[0]
    reply_move, reply_san = validated[1]
    mate_move, mate_san = validated[2]

    frame = render_beat(
        board,
        "JOSPEM vs MAGNUS CARLSEN • DEC 3, 2026",
        "Find the Finishing Check",
        "White to move",
        "The game is on the line. Find White's forcing move.",
        highlights=[chess.A6, chess.B4],
    )
    frames.append((frame, "In Jospem versus Magnus Carlsen, White has a forcing move. Can you spot the check?", 3.0))

    actual_arrow = (actual_move.from_square, actual_move.to_square, (255, 196, 92, 255))
    board.push(actual_move)
    frame = render_beat(
        board,
        "ACTUAL GAME MOVE",
        "The Rook Check",
        f"52.{actual_san}",
        "Played in the game: Ra6 check.",
        highlights=[chess.A6, chess.A5],
        arrows=[actual_arrow],
    )
    frames.append((frame, "Jospem played rook to a6 with check. Magnus resigned here.", 3.5))

    reply_arrow = (reply_move.from_square, reply_move.to_square, (74, 196, 255, 255))
    board.push(reply_move)
    frame = render_beat(
        board,
        "STOCKFISH VARIATION • NOT PLAYED",
        "If Black Tries Kb5",
        f"52...{reply_san}",
        "An engine continuation, not a game move.",
        highlights=[chess.A5, chess.B5],
        arrows=[reply_arrow],
    )
    frames.append((frame, "The game ended by resignation. Stockfish's continuation examines the best king reply: Kb5.", 4.0))

    mate_arrow = (mate_move.from_square, mate_move.to_square, (255, 126, 92, 255))
    board.push(mate_move)
    frame = render_beat(
        board,
        "STOCKFISH VARIATION • NOT PLAYED",
        "Rxb4 Is Checkmate",
        f"53.{mate_san}",
        "The engine line ends in mate.",
        highlights=[chess.B4, chess.B5],
        arrows=[mate_arrow],
    )
    frames.append((frame, "Then rook takes b4 is checkmate. This mate is an engine continuation; it was not played in the game.", 4.0))

    frame = render_beat(
        board,
        "TACTICAL POINT",
        "A Checking Rook, No Escape",
        "52.Ra6+ → ...Kb5 → Rxb4#",
        "Only the first move was played.",
        highlights=[chess.B4],
    )
    frames.append((frame, "The key is the forcing rook check. The recorded game ended immediately after it, with Magnus resigning.", 4.0))

    frame = render_beat(
        board,
        "CALL TO ACTION",
        "Would You Have Found It?",
        "Check the forcing moves",
        "Follow for more chess tactics.",
    )
    frames.append((frame, "Would you have found the check? Follow for more chess tactics.", 3.2))

    return frames


def create_audio_track(frames, output_dir):
    clips = []
    cursor = 0.0
    intervals = []

    for index, (_, voiceover, minimum_duration) in enumerate(frames):
        mp3_path = output_dir / f"voice_{index:02}.mp3"
        make_voiceover(voiceover, mp3_path)
        voice_clip = mp.AudioFileClip(str(mp3_path))
        duration = max(minimum_duration, float(voice_clip.duration) + 0.25)
        clips.append(voice_clip.with_start(cursor))
        intervals.append((cursor, cursor + float(voice_clip.duration)))
        cursor += duration
        if index + 1 < len(frames):
            silence = mp.AudioClip(lambda t: np.zeros((2,), dtype=np.float32), duration=0.02, fps=44100)
            clips.append(silence.with_start(cursor - 0.02))

    return mp.CompositeAudioClip(clips), cursor, intervals


def generate_video(output_path, preview=False):
    frames = build_frames(OUTPUT_DIR)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preview_path = OUTPUT_DIR / "preview_frame.jpg"
    frames[0][0].save(preview_path, quality=92)

    if preview:
        print(f"Preview frame: {preview_path}")
        return preview_path

    audio, total_duration, intervals = create_audio_track(frames, OUTPUT_DIR)

    video_clips = []
    cursor = 0.0
    for index, (frame, _, minimum_duration) in enumerate(frames):
        frame_path = OUTPUT_DIR / f"frame_{index:02}.jpg"
        frame.save(frame_path, quality=95)
        start_cursor = cursor
        duration = max(minimum_duration, intervals[index][1] - intervals[index][0] + 0.25)
        clip = mp.ImageClip(str(frame_path)).with_duration(duration).with_start(start_cursor)
        video_clips.append(clip)
        cursor += duration

    total_duration = max(total_duration, cursor)
    video = mp.CompositeVideoClip(video_clips, size=(WIDTH, HEIGHT), bg_color=(9, 18, 38))
    video = video.with_duration(total_duration).with_audio(audio)

    print(f"Rendering {total_duration:.1f}s MP4 to {output_path}")
    video.write_videofile(
        str(output_path),
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        ffmpeg_params=["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        preset="medium",
        threads=os.cpu_count() or 4,
    )
    video.close()
    audio.close()
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate a vertical chess-tactics video.")
    parser.add_argument("--output", default=str(OUTPUT_DIR / "magnus_latest_game.mp4"))
    parser.add_argument("--preview", action="store_true", help="Generate only a preview frame.")
    args = parser.parse_args()

    result = generate_video(args.output, preview=args.preview)
    print(f"Complete: {result}")


if __name__ == "__main__":
    main()
