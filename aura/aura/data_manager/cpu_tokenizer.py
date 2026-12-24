# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Snapshot standard fast tokenizers for CPU readers without importing PyTorch."""

import copy


class CpuTokenizer:
    """The encode, decode and single-conversation template operations used by readers."""

    @classmethod
    def from_tokenizer(cls, tokenizer):
        if (not getattr(tokenizer, "is_fast", False)
                or tokenizer.clean_up_tokenization_spaces or tokenizer.split_special_tokens):
            return None
        standard = {"transformers.tokenization_utils_base", "transformers.tokenization_utils_fast",
                    "transformers.tokenization_utils_tokenizers"}
        for method in ("encode", "decode", "_encode_plus", "_batch_encode_plus", "_decode", "apply_chat_template"):
            function = getattr(getattr(tokenizer, method, None), "__func__", None)
            if method == "_batch_encode_plus" and function is None:
                continue  # Transformers 5 performs batching inside _encode_plus.
            if getattr(function, "__module__", None) not in standard:
                return None
        from tokenizers import Tokenizer

        result = cls()
        result.backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        result.backend.no_padding()
        result.backend.no_truncation()
        result.special_tokens_map = copy.deepcopy(tokenizer.special_tokens_map)
        result.chat_template = copy.deepcopy(tokenizer.chat_template)
        return result

    def encode(self, text, add_special_tokens=True):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, tokens, skip_special_tokens=False):
        return self.backend.decode(list(tokens), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, conversation, *, tokenize=True, add_generation_prompt=False,
                            return_dict=False):
        from transformers.utils.chat_template_utils import render_jinja_template

        template = self.chat_template
        if isinstance(template, dict):
            if "default" not in template:
                raise ValueError("Multiple chat templates require an explicit default")
            template = template["default"]
        if not template:
            raise ValueError("Tokenizer has no chat template")
        rendered, _ = render_jinja_template(
            conversations=[conversation], chat_template=template,
            add_generation_prompt=add_generation_prompt, **self.special_tokens_map,
        )
        if not tokenize:
            if return_dict:
                raise ValueError("return_dict requires tokenize=True")
            return rendered[0]
        ids = self.encode(rendered[0], add_special_tokens=False)
        return {"input_ids": ids} if return_dict else ids
