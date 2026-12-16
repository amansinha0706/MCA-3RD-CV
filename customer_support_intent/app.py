import json, re
from pathlib import Path
import numpy as np
import torch
import streamlit as st
from common import IntentNet,encode,tokenize
ROOT=Path(__file__).parent; ART=ROOT/'artifacts'
RESPONSES={
'card_arrival':'Card delivery timing depends on your provider. Please check your card delivery status in the secure app.',
'card_linking':'To link a card, open the secure banking app and follow its card-linking instructions.',
'exchange_rate':'You can view the current exchange rate in the app before confirming a conversion.',
'card_payment_wrong_exchange_rate':'Please check the exchange rate and fees shown in your transaction details, then contact support if they differ.',
'extra_charge_on_statement':'If you do not recognize a charge, review the transaction and contact your bank through its official channel.',
'pending_cash_withdrawal':'A pending withdrawal may take time to settle. Check the transaction status in your secure app.',
'fiat_currency_support':'Please consult your provider’s supported-currencies page for the current list.',
'card_payment_fee_charged':'Review the transaction details for fees and contact official support if the charge seems incorrect.',
'cash_withdrawal_not_recognised':'If you did not make this withdrawal, freeze your card using your official banking app and contact the bank immediately.',
'card_payment_not_recognised':'If you did not make this payment, freeze your card in the official app and contact your bank immediately.',
'card_swallowed':'If an ATM retained your card, contact your card issuer immediately through its official support channel.',
'card_stolen':'Freeze your card immediately in the official banking app and report it to your card issuer.',
'lost_or_stolen_card':'Freeze your card immediately in the official banking app and report it to your card issuer.',
'card_about_to_expire':'Check the replacement-card instructions in your banking app or contact official support.'}
@st.cache_resource
def load_model():
    vocab=json.loads((ART/'vocab.json').read_text()); labels=json.loads((ART/'labels.json').read_text()); ck=torch.load(ART/'bilstm_attention.pt',map_location='cpu',weights_only=False)
    model=IntentNet(**ck['config']); model.load_state_dict(ck['state_dict']); model.eval(); return vocab,labels,ck['max_len'],model
st.set_page_config(page_title='Intent Support Bot',page_icon='💬',layout='wide'); st.title('Customer Support Intent Classifier'); st.caption('Banking77 · BiLSTM + attention · research demo, not a real banking service')
if not (ART/'bilstm_attention.pt').exists(): st.error('Model not found. Run python train.py first.'); st.stop()
vocab,labels,max_len,model=load_model(); threshold=st.sidebar.slider('Minimum confidence',0.,1.,.55,.01); st.sidebar.caption('Softmax confidence is not calibrated; tune threshold on a separate validation/OOS dataset.')
query=st.text_input('Enter a support message','My card was stolen, please help')
if st.button('Classify') and query.strip():
    ids=torch.tensor([encode(query,vocab,max_len)])
    with torch.no_grad(): logits,att=model(ids); probs=logits.softmax(-1)[0].numpy()
    top=np.argsort(probs)[-3:][::-1]; idx=int(top[0]); conf=float(probs[idx]); st.metric('Predicted intent',labels[idx]); st.metric('Confidence',f'{conf:.1%}')
    st.write('Top 3 predictions:',[(labels[int(i)],round(float(probs[i]),4)) for i in top])
    if conf<threshold: st.warning('I am not sure what you mean. Could you clarify your request or describe the issue in more detail?')
    else: st.info(RESPONSES.get(labels[idx],'I can help route this request. Please use your provider’s secure support channel for account-specific assistance.'))
    tokens=tokenize(query)[:max_len]; weights=att[0,:len(tokens)].numpy(); scale=max(float(weights.max()),1e-8)
    html=' '.join(f'<span style="background:rgba(255,165,0,{0.1+0.85*float(w)/scale:.3f});padding:5px;border-radius:4px;display:inline-block;margin:3px">{__import__("html").escape(t)}</span>' for t,w in zip(tokens,weights))
    st.markdown('**Attention highlights** (darker = higher weight; indicative, not a causal explanation)'); st.markdown(html,unsafe_allow_html=True)
    st.bar_chart({'weight':weights},x_label='Token position',y_label='Attention weight')
