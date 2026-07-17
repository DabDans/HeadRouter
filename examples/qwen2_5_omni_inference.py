#!/usr/bin/env python3
"""Run HeadRouter on one audio file with Qwen2.5-Omni."""

import argparse
import json
from pathlib import Path


_AUDIO_BOS_TOKEN_ID = 151647
_AUDIO_EOS_TOKEN_ID = 151648
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen2.5-Omni checkpoint or Hugging Face model ID")
    parser.add_argument("--audio", type=Path, required=True, help="Input audio file")
    parser.add_argument(
        "--prompt",
        default="Describe the audio in detail.",
        help="Text instruction paired with the audio",
    )
    parser.add_argument("--pruning-ratio", type=float, default=0.6)
    parser.add_argument("--pruning-layer", type=int, default=2)
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=_REPOSITORY_ROOT / "configs" / "qwen2_5_omni_3b" / "layer1",
    )
    parser.add_argument(
        "--routing-config",
        type=Path,
        default=_REPOSITORY_ROOT / "configs" / "qwen2_5_omni_3b" / "routing.json",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--output", type=Path, default=Path("headrouter_result.json"))
    return parser


def _audio_token_span(input_ids) -> tuple[int, int]:
    token_ids = input_ids[0].tolist()
    try:
        start = token_ids.index(_AUDIO_BOS_TOKEN_ID)
        end = token_ids.index(_AUDIO_EOS_TOKEN_ID, start + 1)
    except ValueError as error:
        raise RuntimeError("Qwen processor output does not contain an audio token span") from error
    return start, end


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.audio.is_file():
        raise FileNotFoundError(f"audio file not found: {args.audio}")

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniProcessor

    from headrouter import configure_headrouter
    from headrouter.models.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype="auto",
        attn_implementation=args.attn_implementation,
    )
    model.disable_talker()
    configure_headrouter(
        model,
        pruning_ratio=args.pruning_ratio,
        pruning_layer=args.pruning_layer,
        profile_dir=args.profile_dir,
        routing_config=args.routing_config,
    )

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a careful audio understanding assistant."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(args.audio.resolve())},
                {"type": "text", "text": args.prompt},
            ],
        },
    ]
    audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=True,
    ).to(model.device)
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
            inputs[key] = value.to(model.dtype)

    audio_start, audio_end = _audio_token_span(inputs.input_ids)
    model.thinker.model.config.audio_token_start = audio_start
    model.thinker.model.config.audio_token_num = audio_end - audio_start + 1

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            use_audio_in_video=True,
            return_audio=False,
            thinker_max_new_tokens=args.max_new_tokens,
            thinker_do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    response = processor.batch_decode(
        output_ids[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    route = getattr(model.thinker.model.config, "_headrouter_last_route", None)
    payload = {
        "audio": str(args.audio.resolve()),
        "prompt": args.prompt,
        "response": response,
        "pruning_ratio": args.pruning_ratio,
        "pruning_layer": args.pruning_layer,
        "routing": route,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(response)
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
