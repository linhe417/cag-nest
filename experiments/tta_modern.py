"""Online test-time adaptation updates: BN, Tent, PL, EATA, SAR, DeYO, LAME, T3A, CoTTA.

The gradient-based methods adapt only the affine parameters of the
normalisation layers: BatchNorm if the network has any, otherwise LayerNorm
(vision transformers). BatchNorm networks use batch statistics. Every method
predicts each mini-batch after adapting on it (online, transductive).
  bn       batch statistics only
  tent     entropy minimisation, Adam (Wang et al., 2021)
  pl       hard pseudo-labels with confidence > 0.9, Adam
  eata     entropy minimisation on reliable (entropy < 0.4 ln C) and
           non-redundant (cosine similarity to the running mean prediction
           < 0.05) samples, weighted by exp(-(E - 0.4 ln C)); SGD with
           momentum (Niu et al., 2022). The Fisher anti-forgetting term needs
           clean source data and is omitted (the ETA variant of the paper).
  sar      entropy minimisation on reliable samples with a sharpness-aware
           (SAM, rho = 0.05) update and model recovery when the moving
           average of the loss falls below 0.2 (Niu et al., 2023).
  deyo     entropy minimisation on samples with entropy < 0.5 ln C whose
           pseudo-label probability drops by more than 0.2 when the image is
           cut into a 4 x 4 grid of shuffled patches, weighted by
           exp(-(E - 0.4 ln C)) + exp(PLPD); SGD with momentum, 1e-3 on CIFAR
           (5e-3 collapses at batch 16) (Lee et al., 2024).
  lame     no parameter update: the source model's class probabilities are
           corrected by Laplacian-regularised maximum likelihood over a
           5-nearest-neighbour graph of penultimate features within the batch
           (Boudiaf et al., 2022).
  t3a      no parameter update: the last layer is replaced by class
           prototypes, the means of normalised penultimate features of the
           100 lowest-entropy test points per pseudo-class so far,
           initialised with the classifier weights (Iwasawa and Matsuo, 2021).
  cotta    all parameters updated with Adam (1e-3) towards the predictions
           of an EMA teacher (decay 0.999), averaged over 8 random
           augmentations (flip, shift, noise, contrast) when the source
           model's mean confidence is below 0.92, and 1 % of the weights
           restored to the source values after each step (Wang et al., 2022;
           the paper uses 32 augmentations). Predictions are the teacher's.
  rdumb    eata with the model and optimiser reset to the source every
           RDUMB_PERIOD batches (Press et al., 2023, who reset ETA every 1000
           steps of a stream of millions of images; our continual streams
           have 240 or 960 batches, so the period is 100 batches).
  roid     our re-implementation of ROID from the paper's description
           (Marsden et al., 2024), normalisation parameters only, SGD with
           momentum: soft likelihood ratio loss -sum_c p_c log(p_c / (1 - p_c))
           (p clipped at 0.99) plus a symmetric cross-entropy consistency loss
           between the batch and an augmented copy (augment()), both weighted
           per sample by certainty exp(-entropy) times diversity (1 - cosine
           similarity to the moving average of the predicted class
           distribution, momentum 0.9, rescaled to [0, 1] in the batch);
           weight ensembling with the source after every step (0.99 current,
           0.01 source); predictions corrected by the smoothed batch prior
           (prior correction).
  rmt      a source-free version of RMT (Doebler et al., 2023): student and
           EMA teacher (decay 0.999), all parameters updated with CoTTA's
           optimiser by the symmetric cross-entropy between the student on an
           augmented copy and the teacher on the batch; predictions from the
           sum of student and teacher logits. The source replay and the
           contrastive loss against source prototypes need source data and are
           omitted (as the Fisher term of EATA).
LAME and T3A use the source BatchNorm statistics; all other methods use
batch statistics.
x may be a numpy array or any object with len() whose slices x[i:j] are numpy
arrays (a stream loaded lazily); batches are read slice by slice. "bn" changes nothing on a network without BatchNorm. The
classifier head (head()) is net.fc for a ResNet and net.heads.head (torchvision)
or net.head (timm) for a ViT. lrs["cotta"], if given, sets CoTTA's optimiser.

With RICH = True, run() also returns the logits of every point and the AETTA
error estimate (Lee et al., 2024, following the authors' code): on every
batch, with the model that makes the prediction (same normalisation
statistics), the model is run AETTA_N = 10 times with dropout on the output of
every ResNet stage (dropout_sites; rate 0.4 / 0.3 / 0.2 for 10 / 100 / 1000
classes); PDD is the mean rate at which the dropout argmax differs from the
prediction, E_avg the entropy of the batch- and sample-averaged dropout
softmax, and the batch error is PDD / (E_avg / ln K)^3 clipped to
[0, 1 - 1/K], smoothed over the stream with the code's moving average. The
estimate of a domain is the size-weighted mean over its batches. The rich
output also holds the moving average after every batch ("aetta_ema") and the
batch sizes ("ns"), so that windows of a long stream can be scored.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LR = {"tent": ("adam", 1e-3), "tent_hi": ("adam", 2e-2), "pl": ("adam", 5e-3),
      "eata": ("sgd", 5e-3), "sar": ("sgd", 5e-3), "deyo": ("sgd", 1e-3),
      "rdumb": ("sgd", 5e-3), "roid": ("sgd", 5e-3)}
# ImageNet settings of the original papers (SGD, 0.00025 at batch 64), scaled linearly with the batch.
LR_IMAGENET = {"tent": ("sgd", 2.5e-4), "tent_hi": ("sgd", 2.5e-3), "pl": ("sgd", 2.5e-4),
               "eata": ("sgd", 2.5e-4), "sar": ("sgd", 2.5e-4), "deyo": ("sgd", 2.5e-4),
               "rdumb": ("sgd", 2.5e-4), "roid": ("sgd", 2.5e-4)}
# ViT-B/16 on ImageNet: SGD 0.001 at batch 64 for the LayerNorm parameters, as in the SAR and DeYO
# papers. CoTTA updates all weights; there is no published ViT-B/16 setting and we use SGD 0.00025.
LR_IMAGENET_VIT = {"tent": ("sgd", 1e-3), "tent_hi": ("sgd", 1e-2), "pl": ("sgd", 1e-3),
                   "eata": ("sgd", 1e-3), "sar": ("sgd", 1e-3), "deyo": ("sgd", 1e-3), "cotta": ("sgd", 2.5e-4),
                   "rdumb": ("sgd", 1e-3), "roid": ("sgd", 1e-3)}
NO_GRAD = {"lame", "t3a", "cotta"}
RICH = False
RDUMB_PERIOD = 100
AETTA_N, AETTA_ALPHA = 10, 3.0


def dropout_sites(net):
    """Modules whose output receives dropout: the stages layer1-layer4 of a ResNet (as in the AETTA
    code); for a ViT (timm .blocks, torchvision .encoder.layers) the last block of every quarter."""
    if hasattr(type(net), "blocks") or hasattr(net, "blocks"):
        blocks = net.blocks
        n = len(blocks)
        return [blocks[max(0, round(n * q / 4) - 1)] for q in range(1, 5)]
    if hasattr(net, "layer1"):
        return [getattr(net, f"layer{i}") for i in range(1, 5) if hasattr(net, f"layer{i}")]
    blocks = getattr(net, "blocks", None)
    if blocks is None and hasattr(net, "encoder"):
        blocks = getattr(net.encoder, "layers", None)
    if blocks is None:
        raise ValueError("no dropout sites found for AETTA")
    n = len(blocks)
    return [blocks[max(0, round(n * q / 4) - 1)] for q in range(1, 5)]


class StageDropout:
    """Context manager: dropout (always active) on the outputs of dropout_sites(net)."""

    def __init__(self, net, rate):
        self.net, self.rate, self.hooks = net, rate, []

    def __enter__(self):
        for m in dropout_sites(self.net):
            self.hooks.append(m.register_forward_hook(self.drop))
        return self

    def drop(self, mod, inp, out):
        """Dropout on a block's output; blocks that return a tuple (Hugging Face) get it on the first item."""
        if isinstance(out, tuple):
            return (F.dropout(out[0], self.rate, training=True),) + tuple(out[1:])
        return F.dropout(out, self.rate, training=True)

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def dropout_rate(n_classes):
    return 0.4 if n_classes <= 10 else 0.3 if n_classes <= 100 else 0.2


def aetta_batch(net, xb, pred, probs_fn, n_classes, n_new):
    """AETTA on one batch: (PDD, (E_avg / ln K)^(-alpha) * PDD clipped to [0, 1 - 1/K]).

    probs_fn(xb) gives class probabilities; dropout is active on net while it runs.
    """
    pdd, yavg = 0.0, 0.0
    with torch.no_grad(), StageDropout(net, dropout_rate(n_classes)):
        for _ in range(AETTA_N):
            pr = probs_fn(xb)[-n_new:]
            pdd += float((pr.argmax(1) != pred[-n_new:]).float().mean())
            yavg = yavg + pr.mean(0)
    pdd, yavg = pdd / AETTA_N, yavg / AETTA_N
    ent = float(-(yavg * torch.log(yavg + 1e-6)).sum())
    err = pdd / max(ent / math.log(n_classes), 1e-6) ** AETTA_ALPHA
    return pdd, min(max(err, 0.0), 1.0 - 1.0 / n_classes)


def aetta_trace(batches):
    """The AETTA code's exponential moving average over the stream (0.6 previous, 0.4 new;
    started at the first PDD), one value per batch."""
    ema, out = None, []
    for pdd, err in batches:
        ema = pdd if ema is None else ema
        ema = 0.6 * ema + 0.4 * err
        out.append(ema)
    return out


def aetta_domain(batches, ns):
    """Domain error estimate: aetta_trace averaged over batches weighted by size."""
    return float(np.average(aetta_trace(batches), weights=ns))


def rich_output(preds, confs, logits, errs, ns):
    return np.concatenate(preds), np.concatenate(confs), {
        "logits": np.concatenate(logits).astype(np.float16), "aetta": aetta_domain(errs, ns),
        "aetta_ema": np.array(aetta_trace(errs)), "ns": np.array(ns)}


def batch_at(x, i, b):
    """Batch i:i+b of x as a tensor; a batch of one gets the previous point added."""
    xb = x[i:i + b]
    if len(xb) < 2:
        xb = x[max(0, i - 1):i + b]
    return torch.tensor(np.asarray(xb))


def source_rich(src, x, b, device, n_classes=10):
    """Logits and AETTA estimate of the source model (source statistics), batch by batch."""
    net = src.to(device).eval()
    logits, errs, ns = [], [], []
    for i in range(0, len(x), b):
        xb = torch.tensor(np.asarray(x[i:i + b])).to(device)
        with torch.no_grad():
            lg = net(xb)
        pred = lg.argmax(1)
        errs.append(aetta_batch(net, xb, pred, lambda z: F.softmax(net(z), 1), n_classes, len(xb)))
        ns.append(len(xb))
        logits.append(lg.cpu().numpy())
    return {"logits": np.concatenate(logits).astype(np.float16), "aetta": aetta_domain(errs, ns)}


def has_bn(net):
    return any(isinstance(m, nn.BatchNorm2d) for m in net.modules())


def bn_params(net):
    """Affine parameters of the BatchNorm layers, or of the LayerNorm layers if there is no BatchNorm."""
    kind = nn.BatchNorm2d if has_bn(net) else nn.LayerNorm
    ps = []
    for m in net.modules():
        if isinstance(m, kind) and m.weight is not None:
            ps += [m.weight, m.bias]
    return ps


def head(net):
    """Final linear classifier: net.fc (ResNet), net.heads.head (torchvision ViT) or net.head (timm)."""
    if hasattr(net, "fc"):
        return net.fc
    if hasattr(net, "heads") and hasattr(net.heads, "head"):
        return net.heads.head
    if isinstance(getattr(net, "head", None), nn.Linear):
        return net.head
    raise ValueError("no linear classifier head found")


def entropy(logits):
    return -(F.softmax(logits, 1) * F.log_softmax(logits, 1)).sum(1)


def prepare(src, action, device, lrs=None):
    net = copy.deepcopy(src).to(device)
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.0
    for p in net.parameters():
        p.requires_grad_(False)
    opt = None
    if action != "bn":
        for p in bn_params(net):
            p.requires_grad_(True)
        kind, lr = (lrs or LR)[action]
        opt = torch.optim.Adam(bn_params(net), lr) if kind == "adam" else \
            torch.optim.SGD(bn_params(net), lr, momentum=0.9)
    return net, opt


def run(src, x, action, b, device="cpu", n_classes=10, lrs=None):
    """Returns predicted labels and confidences for every point of x; lrs overrides LR."""
    if action in NO_GRAD:
        return run_other(src, x, action, b, device, n_classes, lrs)
    if action == "roid":
        return run_roid(src, x, b, device, n_classes, lrs)
    if action == "rmt":
        return run_rmt(src, x, b, device, n_classes, lrs)
    net, opt = prepare(src, action, device, lrs)
    margin = 0.4 * math.log(n_classes)
    state = {"mean_prob": None, "ema": None, "init": copy.deepcopy(net.state_dict()),
             "opt_init": copy.deepcopy(opt.state_dict()) if opt is not None else None}
    preds, confs, logits, errs, ns = [], [], [], [], []
    for k, i in enumerate(range(0, len(x), b)):
        xb = batch_at(x, i, b).to(device)
        if action == "rdumb" and k > 0 and k % RDUMB_PERIOD == 0:
            net.load_state_dict(state["init"])
            opt.load_state_dict(state["opt_init"])
            state["mean_prob"] = None
        if opt is not None:
            step(net, opt, xb, action, margin, state)
        n_new = min(b, len(x) - i)
        with torch.no_grad():
            lg = net(xb)
        if RICH:
            errs.append(aetta_batch(net, xb, lg.argmax(1), lambda z: F.softmax(net(z), 1), n_classes, n_new))
            ns.append(n_new)
            logits.append(lg[-n_new:].cpu().numpy())
        pr = F.softmax(lg, 1).cpu().numpy()
        preds.append(pr.argmax(1)[-n_new:])
        confs.append(pr.max(1)[-n_new:])
    if RICH:
        return rich_output(preds, confs, logits, errs, ns)
    return np.concatenate(preds), np.concatenate(confs)


def step(net, opt, xb, action, margin, state):
    logits = net(xb)
    if action.startswith("tent"):
        loss = entropy(logits).mean()
    elif action == "pl":
        pr = F.softmax(logits, 1)
        keep = pr.max(1).values > 0.9
        loss = F.cross_entropy(logits[keep], pr.argmax(1)[keep]) if keep.any() else logits.sum() * 0
    elif action in ("eata", "rdumb"):
        ent = entropy(logits)
        keep = ent < margin
        probs = F.softmax(logits, 1)
        if state["mean_prob"] is not None:
            sim = F.cosine_similarity(state["mean_prob"][None], probs, dim=1)
            keep = keep & (sim.abs() < 0.05)
        if keep.any():
            mp = probs[keep].mean(0).detach()
            state["mean_prob"] = mp if state["mean_prob"] is None else 0.9 * state["mean_prob"] + 0.1 * mp
            coeff = torch.exp(-(ent[keep].detach() - margin))
            loss = (ent[keep] * coeff).mean()
        else:
            loss = logits.sum() * 0
    elif action == "sar":
        sar_step(net, opt, xb, logits, margin, state)
        return
    elif action == "deyo":
        loss = deyo_loss(net, xb, logits, margin)
    else:
        raise ValueError(action)
    opt.zero_grad()
    loss.backward()
    opt.step()


def sar_step(net, opt, xb, logits, margin, state, rho=0.05):
    ent = entropy(logits)
    keep = ent < margin
    if not keep.any():
        return
    params = bn_params(net)
    opt.zero_grad()
    ent[keep].mean().backward()
    grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    norm = torch.sqrt(sum((g ** 2).sum() for g in grads)) + 1e-12
    eps = [rho * g / norm for g in grads]
    with torch.no_grad():
        for p, e in zip(params, eps):
            p.add_(e)
    opt.zero_grad()
    ent2 = entropy(net(xb))
    keep2 = ent2 < margin
    loss2 = ent2[keep2].mean() if keep2.any() else ent2.sum() * 0
    loss2.backward()
    with torch.no_grad():
        for p, e in zip(params, eps):
            p.sub_(e)
    opt.step()
    v = float(loss2.detach())
    state["ema"] = v if state["ema"] is None else 0.9 * state["ema"] + 0.1 * v
    if state["ema"] < 0.2:
        net.load_state_dict(state["init"])
        opt.load_state_dict(state["opt_init"])
        state["ema"] = None


def patch_shuffle(x, grid=4):
    n, c, h, w = x.shape
    ph, pw = h // grid, w // grid
    p = x[:, :, :ph * grid, :pw * grid].reshape(n, c, grid, ph, grid, pw).permute(0, 2, 4, 1, 3, 5)
    p = p.reshape(n, grid * grid, c, ph, pw)
    idx = torch.argsort(torch.rand(n, grid * grid, device=x.device), 1)
    p = p[torch.arange(n, device=x.device)[:, None], idx]
    p = p.reshape(n, grid, grid, c, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(n, c, ph * grid, pw * grid)
    out = x.clone()
    out[:, :, :ph * grid, :pw * grid] = p
    return out


def deyo_loss(net, xb, logits, margin, plpd_min=0.2):
    n_classes = logits.shape[1]
    ent = entropy(logits)
    keep = ent < 1.25 * margin  # 0.5 ln C
    if not keep.any():
        return logits.sum() * 0
    pr = F.softmax(logits[keep], 1)
    cls = pr.argmax(1, keepdim=True)
    with torch.no_grad():
        pr2 = F.softmax(net(patch_shuffle(xb[keep])), 1)
    plpd = (pr.gather(1, cls) - pr2.gather(1, cls)).squeeze(1)
    keep2 = plpd > plpd_min
    if not keep2.any():
        return logits.sum() * 0
    e, d = ent[keep][keep2], plpd[keep2].detach()
    coeff = torch.exp(-(e.detach() - margin)) + torch.exp(d)
    return (e * coeff).mean()


def feats_logits(net, xb):
    box = {}
    hook = head(net).register_forward_hook(lambda m, i, o: box.__setitem__("f", i[0]))
    logits = net(xb)
    hook.remove()
    return box["f"], logits


def lame(probs, feats, knn=5, steps=100):
    n = probs.shape[0]
    if n < 2:
        return probs
    f = F.normalize(feats, dim=1)
    k = min(knn, n - 1)
    idx = (f @ f.T).topk(k + 1, dim=1).indices[:, 1:]
    W = torch.zeros(n, n, device=f.device)
    W.scatter_(1, idx, 1.0)
    unary = -torch.log(probs + 1e-10)
    Y = probs.clone()
    old = math.inf
    for i in range(steps):
        pair = W @ Y
        Y = F.softmax(-unary + pair, 1)
        E = float((unary * Y - pair * Y + Y * torch.log(Y.clamp_min(1e-20))).sum())
        if i > 1 and abs(E - old) <= 1e-8 * abs(old):
            break
        old = E
    return Y


def lame_probs(net):
    def fn(z):
        f, lg = feats_logits(net, z)
        return lame(F.softmax(lg, 1), f)
    return fn


def augment(x, gen):
    n = x.shape[0]
    flip = torch.rand(n, 1, 1, 1, device=x.device, generator=gen) < 0.5
    x = torch.where(flip, x.flip(3), x)
    dx, dy = [int(v) for v in torch.randint(-2, 3, (2,), generator=gen, device=x.device)]
    x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    scale = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=x.device, generator=gen)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * scale + mean
    return x + 0.05 * torch.randn(x.shape, device=x.device, generator=gen)


def run_other(src, x, action, b, device, n_classes=10, lrs=None, filter_k=100, ap=0.92, n_aug=8, decay=0.999,
              restore=0.01):
    net = copy.deepcopy(src).to(device)
    gen = torch.Generator(device=device).manual_seed(0)
    if action in ("lame", "t3a"):
        net.eval()
    else:
        net.train()
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.0
        teacher, anchor = copy.deepcopy(net), copy.deepcopy(net)
        for p in list(teacher.parameters()) + list(anchor.parameters()):
            p.requires_grad_(False)
        source = {k: v.clone() for k, v in net.state_dict().items()}
        kind, lr = (lrs or {}).get("cotta", ("adam", 1e-3))
        opt = torch.optim.Adam(net.parameters(), lr, betas=(0.9, 0.999)) if kind == "adam" else \
            torch.optim.SGD(net.parameters(), lr, momentum=0.9)
    if action == "t3a":
        Wfc = head(net).weight.detach()
        with torch.no_grad():
            p0 = head(net)(Wfc)
        sup, lab, ent = Wfc.clone(), F.one_hot(p0.argmax(1), Wfc.shape[0]).float(), entropy(p0)
    preds, confs, lgs, errs, ns = [], [], [], [], []
    for i in range(0, len(x), b):
        xb = batch_at(x, i, b).to(device)
        n_new = min(b, len(x) - i)
        if action == "lame":
            with torch.no_grad():
                f, logits = feats_logits(net, xb)
                pr = lame(F.softmax(logits, 1), f)
        elif action == "t3a":
            with torch.no_grad():
                f, logits = feats_logits(net, xb)
                sup = torch.cat([sup, f])
                lab = torch.cat([lab, F.one_hot(logits.argmax(1), lab.shape[1]).float()])
                ent = torch.cat([ent, entropy(logits)])
                keep = []
                for k in range(lab.shape[1]):
                    ids = torch.nonzero(lab[:, k] > 0).squeeze(1)
                    keep.append(ids[torch.argsort(ent[ids])[:filter_k]])
                keep = torch.cat(keep)
                sup, lab, ent = sup[keep], lab[keep], ent[keep]
                w = F.normalize(F.normalize(sup, dim=1).T @ lab, dim=0)
                pr = F.softmax(f @ w, 1)
        else:
            out = net(xb)
            with torch.no_grad():
                conf_anchor = F.softmax(anchor(xb), 1).max(1).values.mean()
                t_out = teacher(xb)
                if conf_anchor < ap:
                    t_out = torch.stack([teacher(augment(xb, gen)) for _ in range(n_aug)]).mean(0)
            loss = -(F.softmax(t_out, 1) * F.log_softmax(out, 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), net.parameters()):
                    pt.mul_(decay).add_(ps, alpha=1 - decay)
                for name, p in net.named_parameters():
                    mask = (torch.rand(p.shape, device=device, generator=gen) < restore).float()
                    p.mul_(1 - mask).add_(source[name] * mask)
            pr = F.softmax(t_out, 1)
        if RICH:
            if action == "lame":
                lg = torch.log(pr + 1e-12)
                fn = lame_probs(net)
                dnet = net
            elif action == "t3a":
                lg = f @ w
                fn = (lambda w: lambda z: F.softmax(feats_logits(net, z)[0] @ w, 1))(w)
                dnet = net
            else:
                lg = t_out.detach()
                fn = (lambda z: F.softmax(teacher(z), 1))
                dnet = teacher
            errs.append(aetta_batch(dnet, xb, pr.argmax(1), fn, n_classes, n_new))
            ns.append(n_new)
            lgs.append(lg[-n_new:].cpu().numpy())
        pr = pr.detach().cpu().numpy()
        preds.append(pr.argmax(1)[-n_new:])
        confs.append(pr.max(1)[-n_new:])
    if RICH:
        return rich_output(preds, confs, lgs, errs, ns)
    return np.concatenate(preds), np.concatenate(confs)


def slr_loss(logits, clip=0.99, eps=1e-5):
    p = F.softmax(logits, 1).clamp(max=clip)
    return -(p * torch.log(p / (1 - p) + eps)).sum(1)


def sym_ce(a, b):
    """Symmetric cross-entropy between the predictions of logits a and b, per sample."""
    return -0.5 * ((F.softmax(b, 1) * F.log_softmax(a, 1)).sum(1) + (F.softmax(a, 1) * F.log_softmax(b, 1)).sum(1))


def prior_correct(probs):
    """ROID prior correction: probabilities times the smoothed batch class prior, renormalised."""
    n, k = probs.shape
    prior = probs.mean(0)
    smooth = max(1.0 / n, 1.0 / k) / prior.max()
    out = probs * ((prior + smooth) / (1 + smooth * k))
    return out / out.sum(1, keepdim=True)


def run_roid(src, x, b, device, n_classes, lrs=None, ema=0.9, alpha_src=0.99):
    net, opt = prepare(src, "roid", device, lrs)
    params = bn_params(net)
    source = [p.detach().clone() for p in params]
    gen = torch.Generator(device=device).manual_seed(0)
    mean_prob = torch.full((n_classes,), 1.0 / n_classes, device=device)
    preds, confs, logits_out, errs, ns = [], [], [], [], []
    for i in range(0, len(x), b):
        xb = batch_at(x, i, b).to(device)
        n_new = min(b, len(x) - i)
        logits = net(xb)
        probs = F.softmax(logits, 1)
        with torch.no_grad():
            div = 1 - F.cosine_similarity(mean_prob[None], probs, dim=1)
            div = (div - div.min()) / (div.max() - div.min()) if div.max() > div.min() else torch.ones_like(div)
            weight = torch.exp(-entropy(logits)) * div
        aug = net(augment(xb, gen))
        loss = (weight * (slr_loss(logits) + sym_ce(aug, logits))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            mean_prob = ema * mean_prob + (1 - ema) * probs.mean(0).detach()
            for p, p0 in zip(params, source):
                p.mul_(alpha_src).add_(p0, alpha=1 - alpha_src)
            lg = net(xb)
            pr = prior_correct(F.softmax(lg, 1))
        if RICH:
            errs.append(aetta_batch(net, xb, pr.argmax(1), lambda z: prior_correct(F.softmax(net(z), 1)),
                                    n_classes, n_new))
            ns.append(n_new)
            logits_out.append(torch.log(pr[-n_new:] + 1e-12).cpu().numpy())
        pr = pr.cpu().numpy()
        preds.append(pr.argmax(1)[-n_new:])
        confs.append(pr.max(1)[-n_new:])
    if RICH:
        return rich_output(preds, confs, logits_out, errs, ns)
    return np.concatenate(preds), np.concatenate(confs)


def run_rmt(src, x, b, device, n_classes, lrs=None, decay=0.999):
    net = copy.deepcopy(src).to(device)
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.0
    teacher = copy.deepcopy(net)
    for p in teacher.parameters():
        p.requires_grad_(False)
    kind, lr = (lrs or {}).get("rmt", (lrs or {}).get("cotta", ("adam", 1e-3)))
    opt = torch.optim.Adam(net.parameters(), lr) if kind == "adam" else \
        torch.optim.SGD(net.parameters(), lr, momentum=0.9)
    gen = torch.Generator(device=device).manual_seed(0)
    preds, confs, logits_out, errs, ns = [], [], [], [], []
    for i in range(0, len(x), b):
        xb = batch_at(x, i, b).to(device)
        n_new = min(b, len(x) - i)
        with torch.no_grad():
            t_out = teacher(xb)
        s_aug = net(augment(xb, gen))
        loss = sym_ce(s_aug, t_out).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pt, ps in zip(teacher.parameters(), net.parameters()):
                pt.mul_(decay).add_(ps, alpha=1 - decay)
            lg = net(xb) + teacher(xb)
            pr = F.softmax(lg, 1)
        if RICH:
            errs.append(aetta_batch(net, xb, pr.argmax(1), lambda z: F.softmax(net(z) + teacher(z), 1),
                                    n_classes, n_new))
            ns.append(n_new)
            logits_out.append(lg[-n_new:].cpu().numpy())
        pr = pr.cpu().numpy()
        preds.append(pr.argmax(1)[-n_new:])
        confs.append(pr.max(1)[-n_new:])
    if RICH:
        return rich_output(preds, confs, logits_out, errs, ns)
    return np.concatenate(preds), np.concatenate(confs)
