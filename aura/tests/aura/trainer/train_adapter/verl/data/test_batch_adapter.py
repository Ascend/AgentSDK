#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# AgentSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from unittest.mock import Mock

import pytest
import torch

from aura.trainer.train_adapter.verl.data.batch_adapter import (
    METADATA, TOKEN_IDS, adapt_collated_batch, generation_fields,
)
from aura.trainer.train_adapter.verl.data.format_resolver import DatasetInputError


@pytest.mark.parametrize('prompt_key', ['prompt', 'raw_prompt'])
@pytest.mark.parametrize('answer', ['', 'literal answer', 42, {'answer': 'structured'}])
def test_prompt_fallback_and_native_answers(prompt_key, answer):
    messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': 'reply'},
                {'role': 'user', 'content': 'last question'}]
    collated = {TOKEN_IDS: [[1, 2]], prompt_key: [messages],
                'reward_model': [{'ground_truth': answer}], 'sample_uid': ['row-0']}
    batch = adapt_collated_batch(collated, ['labels'])
    assert batch[METADATA][0]['raw_prompt'] == messages
    tokenizer, parse = Mock(), Mock()
    tokenizer.decode.side_effect = AssertionError('native answers must not be decoded')
    result = generation_fields(batch, ['labels'], tokenizer, parse)
    assert result['question'] == ['last question']
    assert result['ground_truth'] == [answer]
    assert result['raw_prompt'] == [messages]
    assert result['sample_uid'] == ['row-0']
    tokenizer.decode.assert_not_called()
    parse.assert_not_called()
    result['raw_prompt'][0][0]['content'] = 'mutated'
    assert messages[0]['content'] == 'question'


def test_generation_fallback_with_identity_only_in_batch_column():
    messages = [{'role': 'user', 'content': 'question'}]
    batch = {METADATA: [{'prompt': messages, 'labels': 'answer', '_raw_keys': ['labels']}],
             'sample_uid': ['row-0']}
    result = generation_fields(batch, ['labels'], Mock(), Mock())
    assert result['question'] == ['question']
    assert result['ground_truth'] == ['answer']
    assert result['sample_uid'] == ['row-0']


@pytest.mark.parametrize('invalid', [None, [], 'plain string'])
def test_invalid_prompt_fails_with_dataset_error(invalid):
    with pytest.raises(DatasetInputError, match='prompt'):
        adapt_collated_batch({TOKEN_IDS: [[1]], 'prompt': [invalid]}, [])
    with pytest.raises(DatasetInputError, match='prompt'):
        generation_fields({METADATA: [{'prompt': invalid}]}, [], Mock(), Mock())


def test_legacy_token_labels_are_still_decoded():
    tokenizer = Mock(name_or_path='qwen')
    tokenizer.decode.side_effect = ['chat text', 'decoded answer']
    parse = Mock(return_value=[{'role': 'user', 'content': 'question'}])
    batch = {'prompts': [torch.tensor([1, 2])], 'labels': [torch.tensor([3])]}
    fields = generation_fields(batch, ['labels'], tokenizer, parse)
    assert fields == {'question': ['question'], 'ground_truth': ['decoded answer']}
    assert tokenizer.decode.call_count == 2
