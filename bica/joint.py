"""Exact finite-state model for seven concurrent diseases on two eyes."""
import torch
from torch import nn
import torch.nn.functional as F


class Joint(nn.Module):
    """The disease codes are in D G C A H M O order. 0/1/2/3 = absent/L/R/both."""
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        state = (torch.arange(4**7)[:,None] >> (2*torch.arange(7))) & 3
        left, right = (state & 1).float(), (state >> 1).float()
        present = (state != 0).float()
        i,j = torch.triu_indices(7,7,offset=1)
        pair = present[:,i] * present[:,j]
        shared = ((state[:,i] & state[:,j]) != 0).float()
        locations = torch.cat([left,right],1)
        # The first state is the sole N configuration.
        patient = torch.cat([(present.sum(1,keepdim=True)==0).float(),present],1)
        features = [locations, patient, left*right, pair, 2*shared-pair]
        for name, m in zip(['eye','patient','both','pair','contrast'],features):
            self.register_buffer(name,m.contiguous(),persistent=False)
        self.b = nn.Parameter(torch.zeros(7))
        self.w = nn.Parameter(torch.zeros(21))
        self.beta = nn.Parameter(torch.tensor(0.))
        self.delta = nn.Parameter(torch.zeros(21))

    def energy(self, z):
        # z is [batch,2,8] after shared encoding and canonical right-eye mirroring.
        logits = z.float()
        unary = logits[:,:,1:].reshape(len(z),14) @ self.eye.T
        n_score = logits[:,:,0].amin(1,keepdim=True)
        energy = unary + n_score*self.patient[:,0] + self.both @ (2*self.b.tanh())
        if self.variant in ('patient','patient_no_text','spatial','spatial_no_text'):
            energy = energy + self.pair @ self.w.tanh()
        if self.variant in ('spatial','spatial_no_text'):
            # Shared slope plus shrunk, bounded disease-pair deviations.
            effect = .5 * (self.beta + .25*self.delta).tanh()
            energy = energy + self.contrast @ effect
        return energy

    def log_partitions(self, energy, y, obs):
        """Partial labels constrain the sum. Unknown locations are marginalized."""
        compatible = (self.patient[None,:,:] == y[:,None,:]).all(-1)
        known = obs.reshape(len(obs),14)[:,None,:]
        allowed = compatible & ((known<0) | (self.eye[None,:,:]==known)).all(-1)
        log_z = torch.logsumexp(energy,1)
        log_y = torch.logsumexp(energy.masked_fill(~compatible,-torch.inf),1)
        log_obs = torch.logsumexp(energy.masked_fill(~allowed,-torch.inf),1)
        return log_z,log_y,log_obs

    def forward(self,z,y=None,obs=None):
        with torch.autocast(device_type=z.device.type,enabled=False):
            energy = self.energy(z.float())
            if y is None:
                return energy.softmax(1) @ self.patient
            if self.variant.endswith('_no_text'):
                obs = torch.full_like(obs,-1)
            a,b,c = self.log_partitions(energy,y,obs)
            return ((a-b) + .5*(b-c)).mean()/7


class EyeModel(nn.Module):
    def __init__(self, variant, backbone, pretrained=True):
        super().__init__()
        if backbone == 'debug':
            self.encoder = nn.Sequential(nn.Conv2d(3,16,5,4,2), nn.GELU(),
                                         nn.Conv2d(16,32,3,2,1), nn.GELU(),
                                         nn.AdaptiveAvgPool2d(1), nn.Flatten())
            dim = 32
        else:
            import timm
            self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
            dim = self.encoder.num_features
            if hasattr(self.encoder,'set_grad_checkpointing'):
                self.encoder.set_grad_checkpointing(enable=True)
        self.head = nn.Sequential(nn.LayerNorm(dim),nn.Dropout(.2),nn.Linear(dim,8))
        with torch.no_grad():
            self.head[-1].bias.fill_(-2.5)
            self.head[-1].bias[0]=0
        self.variant = variant
        self.joint = Joint(variant) if variant not in ('max','max_no_text') else None

    def forward(self,l,r,y=None,obs=None):
        n = len(l)
        z = self.head(self.encoder(torch.cat([l,r],0))).float()
        z = torch.stack((z[:n],z[n:]),1)
        if self.joint is not None:
            return self.joint(z,y,obs)
        scores = torch.cat([z[:,:,0].amin(1,keepdim=True), z[:,:,1:].amax(1)],1)
        if y is None:
            return scores.sigmoid()
        if self.variant=='max_no_text':
            return F.binary_cross_entropy_with_logits(scores,y.float())
        known = obs>=0
        aux = F.binary_cross_entropy_with_logits(z[:,:,1:],obs.float().clamp_min(0),reduction='none')
        return F.binary_cross_entropy_with_logits(scores,y.float()) + .5*(aux*known).sum()/known.sum().clamp_min(1)
