"""Load typed manuscript cases from pickle-free NumPy archives."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from case_codec import decode
from data_paths import DATA_ROOT, MANIFEST_PATH, SCHEMA_ROOT


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _restore(node, arrays):
    kind = node['type']
    if kind == 'array':
        array = arrays[node['key']].copy()
        if node['object_encoded']:
            values = [decode(json.loads(str(x))) for x in array.flat]
            array = np.asarray(values, dtype=object).reshape(array.shape)
        return array
    if kind == 'scalar':
        return _restore(node['value'], arrays).item()
    if kind == 'literal':
        return decode(node['value'])
    if kind == 'mapping':
        return {decode(k): _restore(v, arrays) for k, v in node['items']}
    if kind in ('list', 'tuple', 'set'):
        values = [_restore(v, arrays) for v in node['items']]
        return {'list': list, 'tuple': tuple, 'set': set}[kind](values)
    if kind == 'frame':
        columns, index = decode(node['columns']), decode(node['index'])
        frame = pd.DataFrame({key: _restore(value, arrays) for key, value in zip(columns, node['values'])}, index=index)
        for column, dtype in zip(columns, node['dtypes']):
            frame[column] = frame[column].astype(dtype)
        return frame
    raise ValueError('Unknown dataset schema type: ' + kind)


def load_case(action_id):
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    if action_id not in manifest:
        raise ValueError('Unknown action: ' + action_id)
    record = manifest[action_id]
    path = DATA_ROOT / 'cases' / (action_id + '.npz')
    schema = SCHEMA_ROOT / (action_id + '.json')
    if not path.is_file():
        raise FileNotFoundError(f'Missing dataset: {path}. Place data next to code, or set HSC_IES_DATA.')
    if sha256(path) != record['npz_sha256'] or sha256(schema) != record['schema_sha256']:
        raise ValueError('Dataset checksum mismatch: ' + action_id)
    with np.load(path, allow_pickle=False) as arrays:
        item = _restore(json.loads(schema.read_text(encoding='utf-8')), arrays)
    return item


def verify_dataset():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    for action in manifest:
        item = load_case(action)
        if set(item) != {'case', 'response'}:
            raise ValueError('Invalid case structure: ' + action)
    print(f'Dataset verified: {len(manifest)} action cases; data directory: {DATA_ROOT}')


if __name__ == '__main__':
    argparse.ArgumentParser(description='Verify the connected manuscript dataset').parse_args()
    verify_dataset()
