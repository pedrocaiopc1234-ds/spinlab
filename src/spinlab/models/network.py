try:
    import torch
    from torch import nn
except ImportError as exc:  # useful error at invocation, package remains inspectable
    torch=None; nn=None; _TORCH_ERROR=exc

class ActorCritic(nn.Module if nn else object):
    """Shared MLP trunk with masked categorical policy and scalar value head."""
    def __init__(self,input_dim=156,hidden_dim=128,hidden_layers=2,dropout=0.0,actions=16):
        if nn is None: raise RuntimeError("PyTorch is required. Install with `pip install -e '.[dev]'`.") from _TORCH_ERROR
        super().__init__(); layers=[]; width=input_dim
        for _ in range(hidden_layers): layers += [nn.Linear(width,hidden_dim),nn.Tanh(),nn.Dropout(dropout)]; width=hidden_dim
        self.trunk=nn.Sequential(*layers); self.policy=nn.Linear(width,actions); self.value=nn.Linear(width,1)
    def forward(self,x,mask=None):
        h=self.trunk(x); logits=self.policy(h)
        if mask is not None: logits=logits.masked_fill(~mask.bool(),torch.finfo(logits.dtype).min)
        return logits,self.value(h).squeeze(-1)

class PositionAwareActorCritic(nn.Module if nn else object):
    """Card/table transformer with average-strategy, regret, and value heads."""
    def __init__(self,input_dim=412,hidden_dim=128,hidden_layers=3,dropout=0.1,actions=16,heads=4):
        if nn is None: raise RuntimeError("PyTorch is required. Install with `pip install -e '.[dev]'`.") from _TORCH_ERROR
        super().__init__()
        self.d_model=hidden_dim
        self.rank_embedding=nn.Embedding(13,hidden_dim)
        self.suit_embedding=nn.Embedding(4,hidden_dim)
        self.zone_embedding=nn.Embedding(2,hidden_dim)
        self.card_slot_embedding=nn.Embedding(7,hidden_dim)
        self.position_token=nn.Sequential(nn.Linear(15,hidden_dim),nn.GELU())
        self.money_token=nn.Sequential(nn.Linear(23,hidden_dim),nn.GELU())
        self.table_token=nn.Sequential(nn.Linear(31,hidden_dim),nn.GELU())
        self.history_token=nn.Sequential(nn.Linear(16,hidden_dim),nn.GELU())
        self.cls_token=nn.Parameter(torch.zeros(1,1,hidden_dim))
        self.token_type=nn.Parameter(torch.zeros(1,27,hidden_dim))
        layer=nn.TransformerEncoderLayer(d_model=hidden_dim,nhead=heads,dim_feedforward=hidden_dim*4,
                                         dropout=dropout,activation="gelu",batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,num_layers=hidden_layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(hidden_dim)
        self.policy=nn.Linear(hidden_dim,actions)
        self.value=nn.Linear(hidden_dim,1)
        self.regret=nn.Linear(hidden_dim,actions)
        nn.init.normal_(self.cls_token,std=0.02)
        nn.init.normal_(self.token_type,std=0.02)

    def forward(self,x,mask=None,return_regrets=False):
        private_cards=torch.topk(x[...,:52],k=2,dim=-1)
        board_cards=torch.topk(x[...,52:104],k=5,dim=-1)
        ids=torch.cat((private_cards.indices,board_cards.indices),dim=-1)
        present=torch.cat((private_cards.values>0,board_cards.values>0),dim=-1)
        zones=torch.tensor([1,1,0,0,0,0,0],device=x.device).expand(x.shape[0],-1)
        slots=torch.arange(7,device=x.device).expand(x.shape[0],-1)
        cards=(self.rank_embedding(ids%13)+self.suit_embedding(ids//13)+
               self.zone_embedding(zones)+self.card_slot_embedding(slots))
        position=torch.cat((x[..., [104,105,114,115,116,130,131,132]],x[...,123:130]),dim=-1)
        money=torch.cat((x[...,106:114],x[...,117:123],x[...,133:142]),dim=-1)
        table=torch.cat((x[...,104:123],x[...,130:142]),dim=-1)
        context=torch.stack((self.position_token(position),self.money_token(money),self.table_token(table)),dim=1)
        history=self.history_token(x[...,156:].reshape(x.shape[0],16,16))
        cls=self.cls_token.expand(x.shape[0],-1,-1)
        tokens=torch.cat((cls,cards,context,history),dim=1)+self.token_type
        padding=torch.cat((torch.zeros((x.shape[0],1),dtype=torch.bool,device=x.device),~present,
                           torch.zeros((x.shape[0],3),dtype=torch.bool,device=x.device),
                           (x[...,156:].reshape(x.shape[0],16,16).abs().sum(-1)==0)),dim=1)
        h=self.norm(self.transformer(tokens,src_key_padding_mask=padding)[:,0])
        logits=self.policy(h)
        if mask is not None: logits=logits.masked_fill(~mask.bool(),torch.finfo(logits.dtype).min)
        value=self.value(h).squeeze(-1)
        regrets=self.regret(h)
        return (logits,value,regrets) if return_regrets else (logits,value)


PositionAwareTransformerCFR=PositionAwareActorCritic
