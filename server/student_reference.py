from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from PIL import Image
def preprocess_image(image):
    image=image.convert('RGB')
    w,h=image.size;scale=256/min(w,h)
    image=image.resize((round(w*scale),round(h*scale)),Image.Resampling.BILINEAR)
    w,h=image.size;left=(w-224)//2;top=(h-224)//2
    image=image.crop((left,top,left+224,top+224))
    x=torch.from_numpy(np.asarray(image,dtype=np.float32).copy()).permute(2,0,1)/255.
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

class CaptionStudent(nn.Module):
    def __init__(self,n_vocab,hidden=512):
        super().__init__();layers=[];channels=3
        for output in [32,64,128,256,256]:
            layers.extend([nn.Conv2d(channels,output,3,2,1,bias=False),nn.GroupNorm(8,output),nn.ReLU(inplace=True)])
            channels=output
        self.encoder=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,hidden))
        self.embedding=nn.Embedding(n_vocab,hidden,padding_idx=0)
        self.lstm=nn.LSTM(hidden*2,hidden,batch_first=True)
        self.dropout=nn.Dropout(.3);self.head=nn.Linear(hidden,n_vocab)

    def decode(self,features,ids):
        visual=torch.tanh(features)
        x=torch.cat([self.embedding(ids),visual[:,None].expand(-1,ids.shape[1],-1)],dim=-1)
        y,_=self.lstm(x,(visual[None],torch.zeros_like(visual)[None]))
        return self.head(self.dropout(y))

    def forward(self,x,ids):return self.decode(self.encoder(x),ids)

    @torch.inference_mode()
    def generate(self,x,max_len=40):
        visual=torch.tanh(self.encoder(x));state=(visual[None],torch.zeros_like(visual)[None])
        token=torch.ones(len(x),1,dtype=torch.long,device=x.device)
        done=torch.zeros(len(x),dtype=torch.bool,device=x.device);result=[]
        for _ in range(max_len-1):
            inputs=torch.cat([self.embedding(token),visual[:,None]],dim=-1)
            y,state=self.lstm(inputs,state);logits=self.head(y[:,-1])
            logits[:,[0,1]]=-torch.inf;token=logits.argmax(-1,keepdim=True);token[done]=2
            result.append(token);done|=token[:,0].eq(2)
            if bool(done.all()):break
        return torch.cat(result,dim=1).tolist()

def decode_student(ids,inverse):
    if 2 in ids:ids=ids[:ids.index(2)]
    return ' '.join(inverse[i] for i in ids if i not in (0,1,2))

def charger_modele(dossier,device='cpu'):
    state=torch.load(Path(dossier)/'best.pt',map_location='cpu',weights_only=True)
    model=CaptionStudent(state['config']['n_vocab'],state['config']['hidden']).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval()
    return model,state['vocab'],state['config']

@torch.inference_mode()
def decrire_image(model,vocab,config,chemin_image):
    device=next(model.parameters()).device
    with Image.open(chemin_image) as im:x=preprocess_image(im).unsqueeze(0).to(device)
    ids=model.generate(x,max_len=config['max_len'])[0]
    return decode_student(ids,{v:k for k,v in vocab.items()})

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('dossier');parser.add_argument('image');parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    model,vocab,config=charger_modele(args.dossier,args.device)
    print(decrire_image(model,vocab,config,args.image))
