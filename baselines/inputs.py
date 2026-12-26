"""Locate original data without redistributing images, patient IDs or split files."""
from pathlib import Path
import hashlib
import json
import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from networks import PairTransform, LABELS

EXPECTED_SPLIT = '692faed5a909d7e363dd0a7410a306344488946b9dc2797ef7db8932baa1bf2f'
EXPECTED_LABELS = 'f661dcc9877c7c2335b388a6bc487ed629c8296035e7ca428bd247c57be97a22'
PARTS=('train','val','test')
EYES=['Left-Fundus','Right-Fundus']


def env_path(name,default):
    return Path(os.environ.get(name,str(default))).expanduser().resolve()


def locate():
    root=Path(__file__).resolve().parents[1]
    data=env_path('BICA_DATA',root/'data')
    work=env_path('BICA_WORK',root/'runs')
    pred=env_path('BICA_PRED',work/'predictions')
    split=env_path('BICA_SPLIT',work/'split_seed_42.json')
    return data/'Traning_Dataset.csv',data/'Training_Dataset',split,pred


def load_data():
    csv,images,split,pred=locate()
    if not csv.is_file() or not images.is_dir():
        raise FileNotFoundError(f'Check BICA_DATA. Missing {csv} or {images}')
    if not split.is_file():
        raise FileNotFoundError('Run scripts/prepare_data.py before training')
    sp=json.loads(split.read_text())
    ids=[sp[k+'_ids'] for k in PARTS]
    identity=json.dumps([sorted(x) for x in ids],separators=(',',':')).encode()
    if hashlib.sha256(identity).hexdigest()!=EXPECTED_SPLIT:
        raise ValueError('Not the locked BiCA-v6 patient split. Check BICA_SPLIT.')
    frame=pd.read_csv(csv,encoding='gb18030',usecols=['ID',*EYES,*LABELS]).dropna(subset=['ID',*EYES]).copy()
    if not (frame.ID==frame.ID.astype(int)).all() or not frame[LABELS].isin([0,1]).all().all():
        raise ValueError('Invalid patient IDs or nonbinary targets')
    frame.ID=frame.ID.astype(int)
    frame=frame.set_index('ID',verify_integrity=True).sort_index()
    all_ids=sum(ids,[])
    if len(set(all_ids))!=len(all_ids) or set(all_ids)!=set(frame.index):
        raise ValueError('Patient split overlap or coverage error')
    digest=hashlib.sha256(frame[LABELS].astype(int).to_csv(lineterminator='\n').encode()).hexdigest()
    if digest!=EXPECTED_LABELS:
        raise ValueError('Labels do not match the original experiment. Check BICA_DATA.')
    used=set()
    for name in frame[EYES].to_numpy().ravel():
        if name in used or Path(name).name!=name or not (images/name).is_file():
            raise ValueError(f'Missing, duplicate or invalid image file {name}')
        used.add(name)
    parts={k:frame.loc[idx,[*EYES,*LABELS]] for k,idx in zip(PARTS,ids)}
    print(f'CSV {csv}\nSplit {split}\nOriginal predictions {pred} (exists={pred.is_dir()})',flush=True)
    for part,d in parts.items():
        print(part,len(d),'multi',int((d[LABELS].sum(axis=1)>1).sum()),flush=True)
    return parts,images,pred


class Pairs(Dataset):
    def __init__(self,df,images,train):
        self.labels=df[LABELS].to_numpy('float32')
        self.ids=df.index.to_numpy(int)
        self.files=df[EYES].to_numpy()
        self.images=images
        self.transform=PairTransform(384,train)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,i):
        a,b=self.files[i]
        with Image.open(self.images/a) as left, Image.open(self.images/b) as right:
            l,r=self.transform(left,right)
        return l,r,self.labels[i],self.ids[i]


def loader(df,args,train=False):
    return DataLoader(Pairs(df,args.images,train),batch_size=args.batch,shuffle=train,
                      num_workers=args.workers,pin_memory=args.device=='cuda',
                      persistent_workers=False,drop_last=False)
