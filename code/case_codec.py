"""Portable typed JSON for trusted case snapshots; no pickle or external paths."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def encode(value):
    if isinstance(value,pd.DataFrame):
        return dict(kind='frame',columns=encode(list(value.columns)),index=encode(list(value.index)),
                    data=encode(value.to_numpy(dtype=object).tolist()),dtypes=[str(x) for x in value.dtypes])
    if isinstance(value,np.ndarray):return dict(kind='array',dtype=str(value.dtype),data=encode(value.tolist()))
    if isinstance(value,np.generic):return encode(value.item())
    if isinstance(value,dict):return dict(kind='mapping',items=[[encode(k),encode(v)] for k,v in value.items()])
    if isinstance(value,(tuple,set)):return dict(kind=type(value).__name__,items=[encode(x) for x in value])
    if isinstance(value,list):return [encode(x) for x in value]
    if value is pd.NA or (isinstance(value,float) and np.isnan(value)):return dict(kind='nan')
    if isinstance(value,Path):return str(value)
    if value is None or isinstance(value,(str,bool,int,float)):return value
    raise TypeError('Unsupported case value: '+str(type(value)))


def decode(value):
    if isinstance(value,list):return [decode(x) for x in value]
    if not isinstance(value,dict):return value
    kind=value['kind']
    if kind=='nan':return np.nan
    if kind=='mapping':return {decode(k):decode(v) for k,v in value['items']}
    if kind in ('tuple','set'):return (tuple if kind=='tuple' else set)(decode(value['items']))
    if kind=='array':return np.asarray(decode(value['data']),dtype=value['dtype'])
    if kind=='frame':
        frame=pd.DataFrame(decode(value['data']),columns=decode(value['columns']),index=decode(value['index']))
        for col,dtype in zip(frame.columns,value['dtypes']):frame[col]=frame[col].astype(dtype)
        return frame
    raise ValueError('Unsupported case encoding: '+str(kind))


def save(path,value):
    Path(path).write_text(json.dumps(encode(value),ensure_ascii=False,allow_nan=False),encoding='utf-8')


def load(path):
    return decode(json.loads(Path(path).read_text(encoding='utf-8')))
