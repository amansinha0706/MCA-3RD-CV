import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
import torch
import torch.nn.functional as F

def predict_intent(model, text, threshold=0.70):
    model.eval()

    # Use your existing tokenizer and vocabulary
    tokens = preprocess_text(text)
    input_ids = encode_text(tokens)

    input_tensor = torch.tensor([input_ids])

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)

    confidence, predicted = torch.max(probabilities, dim=1)

    confidence = confidence.item()
    predicted = predicted.item()

    if confidence < threshold:
        return {
            "intent": "out_of_scope_or_uncertain",
            "confidence": confidence
        }

    return {
        "intent": intent_labels[predicted],
        "confidence": confidence
    }


def evaluate(model,loader,device):
    model.eval(); probs=[]; gold=[]
    with torch.no_grad():
        for x,y in loader:
            logits,_=model(x.to(device)); probs.extend(logits.softmax(-1).cpu().numpy()); gold.extend(y.numpy())
    probs=np.asarray(probs); gold=np.asarray(gold); pred=probs.argmax(1)
    return dict(accuracy=float(accuracy_score(gold,pred)),macro_f1=float(f1_score(gold,pred,average='macro',zero_division=0)),top3=float(np.mean([g in np.argsort(row)[-3:] for g,row in zip(gold,probs)]))),gold,pred,probs

def main(a):
    seed_everything(a.seed); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset('PolyAI/banking77'); train=ds['train']; test=ds['test']
    names=train.features['label'].names; texts=list(train['text']); labels=list(train['label'])
    tr,va=train_test_split(np.arange(len(texts)),test_size=.12,random_state=a.seed,stratify=labels)
    tr_text=[texts[i] for i in tr]; va_text=[texts[i] for i in va]; tr_y=[labels[i] for i in tr]; va_y=[labels[i] for i in va]
    te_text=list(test['text']); te_y=list(test['label']); vocab=build_vocab(tr_text,max_size=a.vocab_size)
    save_json(out/'vocab.json',vocab); save_json(out/'labels.json',names)
    emb,found=load_glove(a.glove,vocab,a.emb_dim); print('GloVe matches:',found,'/',len(vocab))
    device='cuda' if torch.cuda.is_available() else 'cpu'; print('Device:',device)
    dl=lambda tx,ys,shuffle=False: DataLoader(TextData(tx,ys,vocab,a.max_len),batch_size=a.batch_size,shuffle=shuffle)
    train_dl=dl(tr_text,tr_y,True); val_dl=dl(va_text,va_y); test_dl=dl(te_text,te_y)
    results={}; best_models={}
    for variant,bi,att in [('lstm',False,False),('bilstm',True,False),('bilstm_attention',True,True)]:
        print('\nTraining',variant)
        model=IntentNet(len(vocab),len(names),a.emb_dim,a.hidden,a.dropout,bi,att,emb).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr); loss_fn=nn.CrossEntropyLoss(); best=-1; patience=0
        for epoch in range(a.epochs):
            model.train(); losses=[]
            for x,y in train_dl:
                x=x.to(device); y=y.to(device); optimizer.zero_grad(); logits,_=model(x); loss=loss_fn(logits,y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); losses.append(loss.item())
            metrics,_,_,_=evaluate(model,val_dl,device)
            print(f"{variant} epoch {epoch+1}: loss={np.mean(losses):.4f}, val macro-F1={metrics['macro_f1']:.4f}")
            if metrics['macro_f1']>best:
                best=metrics['macro_f1']; patience=0
                config=dict(vocab_size=len(vocab),n_classes=len(names),emb_dim=a.emb_dim,hidden=a.hidden,dropout=a.dropout,bidirectional=bi,attention=att)
                torch.save({'state_dict':model.state_dict(),'config':config,'max_len':a.max_len},out/f'{variant}.pt')
            else:
                patience+=1
                if patience>=a.patience: break
        checkpoint=torch.load(out/f'{variant}.pt',map_location=device,weights_only=False); model.load_state_dict(checkpoint['state_dict'])
        metrics,gold,pred,probs=evaluate(model,test_dl,device); results[variant]=metrics; print('TEST:',metrics)
        if variant=='bilstm_attention':
            save_json(out/'classification_report.json',classification_report(gold,pred,target_names=names,output_dict=True,zero_division=0))
            cm=confusion_matrix(gold,pred,labels=list(range(len(names)))); pairs=sorted([(int(cm[i,j]),names[i],names[j]) for i in range(len(names)) for j in range(len(names)) if i!=j and cm[i,j]],reverse=True)[:20]
            save_json(out/'confused_pairs.json',[dict(count=n,true=t,predicted=p) for n,t,p in pairs]); print('Most confused:',pairs[:10])
            np.savez(out/'test_predictions.npz',gold=gold,pred=pred,probs=probs)
            # Save a sample attention visualization.
            model.eval(); sample=te_text[0]; x=torch.tensor([encode(sample,vocab,a.max_len)],device=device)
            with torch.no_grad(): _,weights=model(x)
            tokens=tokenize(sample)[:a.max_len]; plt.figure(figsize=(max(7,len(tokens)*.55),2.8)); plt.bar(range(len(tokens)),weights[0,:len(tokens)].cpu().numpy()); plt.xticks(range(len(tokens)),tokens,rotation=50,ha='right'); plt.tight_layout(); plt.savefig(out/'attention_sample.png',dpi=160); plt.close()
    tfidf=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True)
    Xtr=tfidf.fit_transform(tr_text); Xte=tfidf.transform(te_text)
    baseline=LogisticRegression(max_iter=1500,class_weight='balanced'); baseline.fit(Xtr,tr_y); bp=baseline.predict_proba(Xte); bpred=baseline.classes_[bp.argmax(1)]
    results['tfidf_logreg']=dict(accuracy=float(accuracy_score(te_y,bpred)),macro_f1=float(f1_score(te_y,bpred,average='macro',zero_division=0)),top3=float(np.mean([g in baseline.classes_[np.argsort(row)[-3:]] for g,row in zip(te_y,bp)])))
    joblib.dump((tfidf,baseline),out/'tfidf_logreg.joblib'); save_json(out/'metrics.json',results)
    print('\nFinal test metrics:\n',json.dumps(results,indent=2)); print('Saved to',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default='artifacts'); parser.add_argument('--glove',default=None,help='Path to glove.6B.100d.txt; optional random embeddings fallback'); parser.add_argument('--emb-dim',type=int,default=100); parser.add_argument('--vocab-size',type=int,default=20000); parser.add_argument('--max-len',type=int,default=64); parser.add_argument('--hidden',type=int,default=128); parser.add_argument('--dropout',type=float,default=.3); parser.add_argument('--epochs',type=int,default=12); parser.add_argument('--patience',type=int,default=3); parser.add_argument('--batch-size',type=int,default=64); parser.add_argument('--lr',type=float,default=.001); parser.add_argument('--seed',type=int,default=42); main(parser.parse_args())
