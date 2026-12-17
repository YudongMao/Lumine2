"""Verify bit-exact alignment between ms-swift Qwen3.5 template encoding and SASH AutoProcessor."""

import os
from pathlib import Path
import tempfile

from PIL import Image
from transformers import AutoProcessor
from swift import get_processor, get_template

MODEL_DIR = Path(os.environ.get("MODEL_PATH", "/models"))
GAME_PROMPT = Path("/workspace/client/prompts/games/strinova_cn.txt")
DEFAULT_PROMPT = Path("/workspace/server/sash/assets/default_prompt.txt")


def build_training_system_prompt(thinking_mode: str, instruction: str) -> str:
    trained = DEFAULT_PROMPT.read_text(encoding="utf-8")
    marker = "**运行模式**"
    _, sep, ending = trained.rpartition(marker)
    if not sep or "<thinking_mode>" not in ending or "<instruction>" not in ending:
        raise RuntimeError("Unexpected server/sash/assets/default_prompt.txt format")
    game_body = GAME_PROMPT.read_text(encoding="utf-8-sig").rstrip()
    return (
        game_body
        + "\n\n"
        + marker
        + ending.replace("<thinking_mode>", thinking_mode)
        .replace("<instruction>", instruction)
        .rstrip()
    )


def verify_case(name: str, swift_tmpl, sash_proc, img: Image.Image, img_path: str, sys_prompt: str, turns: list[tuple[str, bool]]) -> None:
    swift_msgs = [{"role": "system", "content": sys_prompt}]
    sash_msgs = [{"role": "system", "content": sys_prompt}]
    expected_supervised = []

    for reply, has_loss in turns:
        swift_msgs.append({"role": "user", "content": "<image>"})
        swift_msgs.append({"role": "assistant", "content": reply, "loss": has_loss})
        sash_msgs.append({"role": "user", "content": [{"type": "image"}]})
        sash_msgs.append({"role": "assistant", "content": reply})
        if has_loss:
            expected_supervised.append(reply + "<|im_end|>\n")

    enc = swift_tmpl.encode({"messages": swift_msgs, "images": [img_path] * len(turns)})
    swift_ids = enc["input_ids"]
    labels = enc["labels"]
    swift_grid = enc["image_grid_thw"].tolist()

    sash_text = sash_proc.apply_chat_template(sash_msgs, tokenize=False, add_generation_prompt=False)
    sash_out = sash_proc(text=[sash_text], images=[img] * len(turns), return_tensors="pt")
    sash_ids = sash_out["input_ids"][0].tolist()
    sash_grid = sash_out["image_grid_thw"].tolist()

    tok = sash_proc.tokenizer
    img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    think_ids = {tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>")} - {None}

    assert swift_grid == [[1, 44, 80]] * len(turns), f"[{name}] unexpected swift grid: {swift_grid}"
    assert sash_grid == swift_grid, f"[{name}] grid mismatch: swift={swift_grid} vs sash={sash_grid}"
    assert swift_ids.count(img_pad_id) == 880 * len(turns), (
        f"[{name}] expected {880 * len(turns)} image_pad tokens, got {swift_ids.count(img_pad_id)}"
    )
    assert not any(tid in think_ids for tid in swift_ids), f"[{name}] unexpected <think> token injected"
    assert swift_ids == sash_ids, (
        f"[{name}] token mismatch vs SASH: len(swift)={len(swift_ids)}, len(sash)={len(sash_ids)}"
    )

    supervised_ids = [x for x in labels if x != -100]
    supervised_text = tok.decode(supervised_ids)
    expected_text = "".join(expected_supervised)
    assert supervised_text == expected_text, (
        f"[{name}] supervised labels mismatch:\n  got:      {supervised_text!r}\n  expected: {expected_text!r}"
    )
    masked_count = sum(1 for x in labels if x == -100)
    print(
        f"[OK] {name}: turns={len(turns)}, total_tokens={len(swift_ids)}, "
        f"image_tokens_per_frame=880, supervised_tokens={len(supervised_ids)}, "
        f"masked_tokens={masked_count}, exact_sash_match=True",
        flush=True,
    )


def main() -> None:
    assert os.environ.get("IMAGE_MAX_TOKEN_NUM") == "2048", (
        f"IMAGE_MAX_TOKEN_NUM must be 2048 (got {os.environ.get('IMAGE_MAX_TOKEN_NUM')!r})"
    )
    swift_proc = get_processor(str(MODEL_DIR), model_type="qwen3_5")
    swift_tmpl = get_template(
        swift_proc,
        template_type="qwen3_5",
        loss_scale="default",
        add_non_thinking_prefix=False,
    )
    swift_tmpl.set_mode("train")
    sash_proc = AutoProcessor.from_pretrained(str(MODEL_DIR))

    a_ep = (
        "<|thought_start|>前方有敌人，准备开镜。<|thought_end|>"
        "<|action_start|>0 0 0<|action_sep|>RB<|action_sep|>RB<|action_sep|>RB"
        "<|action_sep|>RB<|action_sep|>RB<|action_sep|>RB<|action_end|>"
    )
    a_act = (
        "<|action_start|>-5 0 0<|action_sep|>A<|action_sep|>A<|action_sep|>A"
        "<|action_sep|>A<|action_sep|>A<|action_sep|>A<|action_end|>"
    )
    a_reason = (
        "<|thought_start|>目标进入准星，保持瞄准并开火。<|thought_end|>"
        "<|action_start|>0 0 0<|action_sep|>RB LB<|action_sep|>RB LB<|action_sep|>RB"
        "<|action_sep|>RB<|action_sep|>RB<|action_sep|>RB<|action_end|>"
    )

    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        img = Image.new("RGB", (1280, 720), color=(48, 96, 144))
        img.save(tmp.name, format="JPEG", quality=95)

        verify_case(
            "stage1_instant_actions",
            swift_tmpl,
            sash_proc,
            img,
            tmp.name,
            build_training_system_prompt("Instant", "向左平移，保持当前视角。"),
            [(a_act, True), (a_act, True)],
        )
        verify_case(
            "stage2_reasoning_episodic_masked",
            swift_tmpl,
            sash_proc,
            img,
            tmp.name,
            build_training_system_prompt("Adaptive Thinking", "原地开镜瞄准并击倒前方目标。"),
            [(a_ep, False), (a_act, True), (a_reason, True)],
        )

    print("ALL TEMPLATE ALIGNMENT CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
