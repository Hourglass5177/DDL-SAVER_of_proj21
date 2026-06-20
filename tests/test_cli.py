from src.simulator.cli import _collect_trace_params, main, parse_args


def test_response_length_variance_reaches_trace_generator(tmp_path):
    trace_path = tmp_path / "dialogue.jsonl"
    argv = [
        "--trace-type",
        "multi_turn_dialogue",
        "--num-sessions",
        "1",
        "--turns",
        "3",
        "--system-prompt-tokens",
        "64",
        "--query-tokens",
        "16",
        "--response-tokens",
        "32",
        "--response-tokens-std",
        "0.2",
        "--trace-output",
        str(trace_path),
        "--trace-generate-only",
    ]

    args = parse_args(argv)
    params = _collect_trace_params(args)

    assert params["response_tokens_std"] == 0.2
    assert main(argv) == 0
    assert trace_path.read_text(encoding="utf-8").count("\n") == 3


def test_removed_sliding_window_is_not_a_cli_choice():
    args = parse_args(["--trace-type", "beam_search"])

    assert args.trace_type == "beam_search"


def test_zipf_specific_parameters_are_forwarded_without_changing_its_default():
    defaults = _collect_trace_params(parse_args(["--trace-type", "zipf_stress"]))
    explicit = _collect_trace_params(
        parse_args(
            [
                "--trace-type",
                "zipf_stress",
                "--num-requests",
                "7",
                "--arrival-rate",
                "1.5",
                "--output-len",
                "5",
                "--block-size",
                "8",
            ]
        )
    )

    assert "num_requests" not in defaults
    assert explicit["num_requests"] == 7
    assert explicit["arrival_rate"] == 1.5
    assert explicit["output_len"] == 5
    assert explicit["block_size"] == 8


def test_unrelated_trace_parameters_are_not_forwarded():
    params = _collect_trace_params(
        parse_args(
            [
                "--trace-type",
                "beam_search",
                "--num-requests",
                "7",
                "--tool-result-tokens",
                "64",
            ]
        )
    )

    assert "num_requests" not in params
    assert "tool_result_tokens" not in params
