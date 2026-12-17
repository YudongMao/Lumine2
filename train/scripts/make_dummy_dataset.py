"""Generate a tiny synthetic 720p multi-turn JSONL dataset for end-to-end training pipeline dry-run."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

GAME_PROMPT = Path("/workspace/client/prompts/games/strinova_cn.txt")
DEFAULT_PROMPT = Path("/workspace/server/sash/assets/default_prompt.txt")


def build_system_prompt(thinking_mode: str, instruction: str) -> str:
    trained = DEFAULT_PROMPT.read_text(encoding="utf-8")
    marker = "**运行模式**"
    _, sep, ending = trained.rpartition(marker)
    assert sep, "Unexpected default_prompt.txt"
    game_body = GAME_PROMPT.read_text(encoding="utf-8-sig").rstrip()
    return (
        game_body
        + "\n\n"
        + marker
        + ending.replace("<thinking_mode>", thinking_mode)
        .replace("<instruction>", instruction)
        .rstrip()
    )


def make_frame(path: Path, bg: tuple[int, int, int], label: str) -> str:
    img = Image.new("RGB", (1280, 720), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([580, 320, 700, 400], outline=(255, 255, 255), width=3)
    draw.text((40, 40), f"SYNTHETIC DRY-RUN FRAME: {label}", fill=(255, 255, 255))
    img.save(path, format="JPEG", quality=95)
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.out
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    f0 = make_frame(frames_dir / "0001.jpg", (40, 60, 80), "left-01")
    f1 = make_frame(frames_dir / "0002.jpg", (50, 70, 90), "left-02")
    f2 = make_frame(frames_dir / "0003.jpg", (60, 80, 100), "aim-01")
    f3 = make_frame(frames_dir / "0004.jpg", (70, 90, 110), "aim-02")

    ep_thought = (
        "<|thought_start|>观察训练场目标位置，准备横向移动。<|thought_end|>"
        "<|action_start|>0 0 0<|action_sep|>A<|action_sep|>A<|action_sep|>A"
        "<|action_sep|>A<|action_sep|>A<|action_sep|>A<|action_end|>"
    )
    act_left = (
        "<|action_start|>0 0 0<|action_sep|>A<|action_sep|>A<|action_sep|>A"
        "<|action_sep|>A<|action_sep|>A<|action_sep|>A<|action_end|>"
    )
    reason_fire = (
        "<|thought_start|>准星对准前方假人，按住右键开镜并左键射击。<|thought_end|>"
        "<|action_start|>5 0 0<|action_sep|>RB LB<|action_sep|>RB LB<|action_sep|>RB"
        "<|action_sep|>RB<|action_sep|>RB<|action_sep|>RB<|action_end|>"
    )

    samples = [
        {
            "messages": [
                {"role": "system", "content": build_system_prompt("Adaptive Thinking", "持续向左横移，保持当前视角。")},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": ep_thought, "loss": False},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": act_left, "loss": True},
            ],
            "images": [f0, f1],
        },
        {
            "messages": [
                {"role": "system", "content": build_system_prompt("Adaptive Thinking", "原地开镜瞄准并射击前方目标。")},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": ep_thought, "loss": False},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": reason_fire, "loss": True},
            ],
            "images": [f2, f3],
        },
    ]

    jsonl_path = out_dir / "dummy.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for row in samples:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[dummy] Wrote {len(samples)} synthetic samples to {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
