import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter


class ASDLoss(nn.Module):
    def __init__(self, reduction=True):
        super(ASDLoss, self).__init__()
        if reduction == True:
            self.ce = nn.CrossEntropyLoss()

        else:
            self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, logits, labels):
        loss = self.ce(logits, labels)
        return loss


# ArcFace is referred to https://github.com/ronghuaiyang/arcface-pytorch/blob/master/models/metrics.py
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features=128, out_features=200, s=30.0, m=0.7, sub=1, easy_margin=False):
        super(ArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.sub = sub
        self.weight = Parameter(torch.Tensor(out_features * sub, in_features))  # （41，128）
        nn.init.xavier_uniform_(self.weight)

        self.easy_margin = easy_margin
        self.set_margin(m)

    def set_margin(self, m):
        """Set the additive angular margin and every constant derived from it
        (ablation/margin-warmup). Called once from __init__; the warm-up calls it per step."""
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)

        # make the function cos(theta+m) monotonic decreasing while theta in [0°,180°]
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x, label):
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))  # （2，41）

        if self.sub > 1:
            cosine = cosine.view(-1, self.out_features, self.sub)
            cosine, _ = torch.max(cosine, dim=2)
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(min=1e-9))  # （2，41）
        phi = cosine * self.cos_m - sine * self.sin_m  # （2，41）

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)

        one_hot = torch.zeros(cosine.size(), device=x.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.s
        return output

    def forward_permix(self, x, label, lam):
        """PerMix's logit (arXiv 2610.31434, Eq. 3): on the dominant class only, the margin
        term is blended by the dominant-class ratio lam, s*(lam*cos(theta+m) + (1-lam)*cos theta);
        other classes stay s*cos theta. lam = 1 gives forward() exactly. The same
        cos(theta+m) as forward(), including its theta+m > pi fallback (ablation/permix)."""
        assert self.sub == 1 and not self.easy_margin, 'forward_permix: sub=1, easy_margin=False only'
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(min=1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)
        lam = lam.view(-1, 1)
        one_hot = torch.zeros(cosine.size(), device=x.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        output = one_hot * (lam * phi + (1.0 - lam) * cosine) + (1.0 - one_hot) * cosine
        return output * self.s


class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""

    def __init__(self, temperature=0.02, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].[256,2,128]
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """

        batch_size = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        mask = torch.eq(labels, labels.T).float().to(features.device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)  #
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(features.device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)  #
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.9999, skip_keys=(), fix=False):

        self.model = model
        self.ema_model = ema_model
        self.alpha = float(alpha)
        self.fix = bool(fix)
        self.num_updates = 0
        state, ema_state = model.state_dict(), ema_model.state_dict()
        self.params = list(state.values())
        self.ema_params = list(ema_state.values())
        self.wd = 0.02 * 1e-4
        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)
        # Frozen entries are synced by the copy above and then left alone: no EMA
        # blend, and no per-step weight decay (which would shrink a "frozen"
        # branch to 0.72x over 300 epochs). Empty skip_keys => original behaviour.
        skip_keys = set(skip_keys)
        self.updates = [(p, e) for k, p, e in zip(state.keys(), self.params, self.ema_params)
                        if k not in skip_keys]

    def step(self):
        if self.fix:
            # phase3/mfn-v2: warmup EMA decay from epoch 1 and never apply manual
            # weight decay in WeightEMA (which previously shrank BN running_mean /
            # running_var buffers to 0.72x over 300 epochs; AdamW already decays params).
            self.num_updates += 1
            alpha = min(self.alpha, (1.0 + self.num_updates) / (10.0 + self.num_updates))
            one_minus_alpha = 1.0 - alpha
            for param, ema_param in self.updates:
                if ema_param.dtype == torch.float32:
                    ema_param.mul_(alpha)
                    ema_param.add_(param * one_minus_alpha)
            return
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in self.updates:
            if ema_param.dtype == torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param * one_minus_alpha)
                param.mul_(1 - self.wd)
