from examples.qwen2_5_omni_inference import build_parser


def test_example_parser_requires_explicit_model_and_audio_paths():
    args = build_parser().parse_args(
        [
            "--model",
            "Qwen/Qwen2.5-Omni-3B",
            "--audio",
            "sample.wav",
            "--prompt",
            "Transcribe this audio.",
            "--pruning-ratio",
            "0.6",
            "--output",
            "result.json",
        ]
    )

    assert args.model == "Qwen/Qwen2.5-Omni-3B"
    assert args.audio.name == "sample.wav"
    assert args.pruning_ratio == 0.6
    assert args.output.name == "result.json"
