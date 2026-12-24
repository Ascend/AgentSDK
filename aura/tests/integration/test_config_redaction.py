# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.


def test_nested_and_resolved_config_redaction(run_python):
    run_python('''
import os
from copy import deepcopy
from dataclasses import dataclass
from omegaconf import OmegaConf
from aura.base.log.config import redact_config
os.environ['AURA_TEST_SECRET'] = 'unique-resolved-secret'
config = OmegaConf.create({
    'data': {'storage_options': {'key': 'access-value', 'secret': '${oc.env:AURA_TEST_SECRET}',
                                 'headers': {'Authorization': 'Bearer opaque'}}},
    'nested': [{'api_token': '${oc.env:AURA_TEST_SECRET}', 'password': 'password-value'}],
    'url': 's3://user:pass@bucket/path?signature=opaque',
    'batch_size': 8,
})
before = OmegaConf.to_container(config, resolve=False)
safe = redact_config(config)
assert OmegaConf.to_container(config, resolve=False) == before
assert safe['batch_size'] == 8 and safe['url'] == 's3://bucket/path'
OmegaConf.resolve(config)
resolved = redact_config(config)
for secret in ('access-value', 'unique-resolved-secret', 'password-value', 'Bearer opaque', 'signature=opaque'):
    assert secret not in repr(safe) and secret not in repr(resolved)
assert resolved['data']['storage_options'] == '<redacted>'
@dataclass
class Credentials:
    access_key: str = 'dataclass-secret'
    batch_size: int = 4
assert redact_config(Credentials()) == {'access_key': '<redacted>', 'batch_size': 4}
''')
