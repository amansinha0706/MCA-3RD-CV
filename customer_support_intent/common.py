import re, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
PAD, UNK = '<pad>', '<unk>'
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def tokenize(s): return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]",s.lower())
def build_vocab(texts,min_freq=1,max_size=20000):
    from collections import Counter
    c=Counter(t for s in texts for t in tokenize(s))
    return {t:i for i,t in enumerate([PAD,UNK]+[t for t,n in c.most_common() if n>=min_freq][:max_size-2])}
def encode(s,vocab,max_len=64):
    ts=tokenize(s)[:max_len]; ids=[vocab.get(t,1) for t in ts]; return ids+[0]*(max_len-len(ids))
class TextData(Dataset):
    def __init__(self,texts,labels,vocab,max_len): self.x=torch.tensor([encode(t,vocab,max_len) for t in texts],dtype=torch.long); self.y=torch.tensor(labels,dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]
class IntentNet(nn.Module):
    def __init__(self,vocab_size,n_classes,emb_dim=100,hidden=128,dropout=.3,bidirectional=True,attention=True,embeddings=None):
        super().__init__(); self.attention=attention; self.bidirectional=bidirectional
        self.embedding=nn.Embedding(vocab_size,emb_dim,padding_idx=0)
        if embeddings is not None: self.embedding.weight.data.copy_(torch.tensor(embeddings,dtype=torch.float32)); self.embedding.weight.data[0].zero_()
        self.rnn=nn.LSTM(emb_dim,hidden,batch_first=True,bidirectional=bidirectional)
        dim=hidden*(2 if bidirectional else 1)
        if attention: self.score=nn.Linear(dim,1)
        self.dropout=nn.Dropout(dropout); self.fc=nn.Linear(dim,n_classes)
    def forward(self,x):
        mask=x.ne(0); lengths=mask.sum(1).clamp(min=1).cpu()
        e=self.dropout(self.embedding(x)); packed=nn.utils.rnn.pack_padded_sequence(e,lengths,batch_first=True,enforce_sorted=False)
        packed_out,(h,c)=self.rnn(packed); out,_=nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=x.size(1))
        if self.attention:
            scores=self.score(out).squeeze(-1).masked_fill(~mask,-1e9); weights=torch.softmax(scores,dim=1); context=(out*weights.unsqueeze(-1)).sum(1)
        else:
            context=torch.cat([h[-2],h[-1]],dim=1) if self.bidirectional else h[-1]
            weights=mask.float()/mask.sum(1,keepdim=True).clamp(min=1)
        return self.fc(self.dropout(context)),weights

def load_glove(path,vocab,dim=100):
    matrix=np.random.normal(0,.05,(len(vocab),dim)).astype('float32'); matrix[0]=0; found=0
    if not path: return matrix,found
    with open(path,encoding='utf-8') as f:
        for line in f:
            parts=line.rstrip().split(' ')
            if len(parts)!=dim+1: continue
            word=parts[0]
            if word in vocab:
                matrix[vocab[word]]=np.asarray(parts[1:],dtype='float32'); found+=1
    return matrix,found

def save_json(path,obj): Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')
