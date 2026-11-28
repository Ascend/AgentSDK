"""Regression tests for lcb_check_correctness_v2 input_output parsing.

The function used to deserialize sample["input_output"] up to three times per
judgement (once for the global-timeout budget, once in the timeout branch and
once when building per-test details). It now parses lazily and caches the
result, so a judgement must deserialize the payload exactly once.
"""
import json
from unittest.mock import MagicMock, Mock, patch

import pytest


@pytest.fixture(autouse=True, scope="function")
def mock_third_party_imports():
    """Mock all third-party imports pulled in by code_reward."""
    with patch.dict('sys.modules', {
        'rllm': MagicMock(),
        'rllm.rewards': MagicMock(),
        'rllm.rewards.code_utils': MagicMock(),
        'rllm.rewards.code_utils.firejail_exec': MagicMock(),
        'rllm.rewards.code_utils.humanevalplus': MagicMock(),
        'rllm.rewards.code_utils.kodcode': MagicMock(),
        'rllm.rewards.code_utils.livecodebench': MagicMock(),
        'rllm.rewards.code_utils.taco': MagicMock(),
        'rllm.tools': MagicMock(),
        'rllm.tools.code_tools': MagicMock(),
        'rllm.tools.code_tools.code_tool': MagicMock(),
        'rllm.tools.code_tools.together_tool': MagicMock(),
        'rllm.tools.utils': MagicMock(),
    }):
        yield


@pytest.fixture(autouse=True, scope="function")
def mock_multiprocessing():
    """Mock multiprocessing to avoid actual process creation."""
    with patch('multiprocessing.Process') as mock_process:
        mock_process.return_value = Mock()
        yield mock_process


class TestLCBCheckCorrectnessV2JsonCache:
    def test_input_output_parsed_once(self):
        """sample["input_output"] is deserialized once per judgement."""
        mock_input_output = {"inputs": ["1", "2"], "outputs": ["2", "3"]}
        input_output_json = json.dumps(mock_input_output)
        result_list = []
        metadata_list = []

        with patch('agents.math_agent.reward.code_reward.postprocess_lcb_sample') as mock_postprocess:
            mock_postprocess.return_value = {"input_output": input_output_json}

            with patch('multiprocessing.Manager') as mock_manager_class:
                mock_manager = Mock()
                mock_manager.list.side_effect = [result_list, metadata_list]
                mock_manager_class.return_value = mock_manager

                with patch('multiprocessing.Process') as mock_process_class:
                    mock_instance = Mock()
                    mock_instance.is_alive.return_value = False

                    def fake_start():
                        # simulate the child process filling in per-test results
                        result_list.append([True, False])
                        metadata_list.append({})

                    mock_instance.start.side_effect = fake_start
                    mock_process_class.return_value = mock_instance

                    from agents.math_agent.reward import code_reward

                    real_loads = code_reward.json.loads
                    parse_count = []

                    def counting_loads(payload, *args, **kwargs):
                        if payload == input_output_json:
                            parse_count.append(payload)
                        return real_loads(payload, *args, **kwargs)

                    sample = [{"input": "1", "output": "2"}]

                    with patch.object(code_reward.json, 'loads', counting_loads):
                        result, details = code_reward.lcb_check_correctness_v2(sample, "code")

                    assert len(parse_count) == 1
                    assert result is False
                    assert details["total_tests"] == 2
                    assert details["passed_tests"] == 1
                    assert details["all_passed"] is False
                    assert details["test_results"][0]["input"] == "1"
                    assert details["test_results"][1]["expected"] == "3"
                    assert details["test_results"][0]["error"] is None
