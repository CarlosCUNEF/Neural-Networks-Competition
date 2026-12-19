"""
Competición de Deep Learning: clasificación de caras (40 personas) con un MLP.

Script único: carga los datos, define el modelo y todas las técnicas que se
prueban, ejecuta los experimentos y guarda los resultados. Todas las semillas
están fijadas para que cada resultado se pueda reproducir.

Uso:
    python competicion.py --datos RUTA --ronda A          # ejecuta una ronda
    python competicion.py --datos RUTA --resumen A        # tabla de la ronda
"""

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALTO, ANCHO = 80, 70          # cada fila de X es una imagen 80 x 70 aplanada
K = 40                        # número de clases (personas)
SEMILLA_REPARTO = 2027        # fija qué foto de cada persona va a cada parte


# ---------------------------------------------------------------------------
# Datos y repartos
# ---------------------------------------------------------------------------

def cargar_datos(carpeta):
    X = np.load(os.path.join(carpeta, "X_train.npz"))["X"]
    Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]
    X = torch.tensor(X, dtype=torch.float32) / 255.0      # preprocesado: / 255
    Y = torch.tensor(Y, dtype=torch.long)
    return X, Y


def asignar_partes(Y, n_partes, semilla):
    """Reparto estratificado: cada persona reparte sus fotos entre n_partes
    partes (con 6 fotos y 6 partes, una foto por persona en cada parte)."""
    rng = np.random.default_rng(semilla)
    parte = np.empty(len(Y), dtype=int)
    for c in np.unique(Y):
        idx = np.where(Y == c)[0]
        rng.shuffle(idx)
        parte[idx] = np.arange(len(idx)) % n_partes
    return parte


def repartos(Y):
    """Divide las 240 fotos en:
       - test interno: 1 foto por persona (40). No se toca hasta el final.
       - desarrollo: 5 fotos por persona (200), divididas en 5 partes de 40.
         Cada parte sirve de validación una vez (validación cruzada) y la
         parte 0 es la validación del protocolo hold-out."""
    Y = Y.numpy()
    parte = asignar_partes(Y, 6, SEMILLA_REPARTO)
    idx_test = np.where(parte == 5)[0]
    idx_dev = np.where(parte != 5)[0]
    pliegues = []
    for k in range(5):
        val = np.where(parte == k)[0]
        tr = np.setdiff1d(idx_dev, val)
        pliegues.append((tr, val))
    return idx_dev, idx_test, pliegues


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

ACTIVACIONES = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


class CapaFC(nn.Module):
    """Lineal -> BN -> activación -> LRN -> dropout (+ conexión residual)."""

    def __init__(self, d_in, d_out, act, bn, residual, dropout, lrn,
                 residual_proy=True, lrn_alpha=1e-4):
        super().__init__()
        self.lineal = nn.Linear(d_in, d_out)
        self.bn = nn.BatchNorm1d(d_out) if bn else None
        self.act = ACTIVACIONES[act]()
        self.lrn = nn.LocalResponseNorm(lrn, alpha=lrn_alpha) if lrn else None
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        # si cambia la dimensión, la conexión residual pasa por una proyección
        # lineal; con residual_proy=False esa capa no lleva conexión residual
        self.residual = residual and (d_in == d_out or residual_proy)
        self.proy = nn.Linear(d_in, d_out, bias=False) if self.residual and d_in != d_out else None

    def forward(self, x):
        h = self.lineal(x)
        if self.bn is not None:
            h = self.bn(h)
        h = self.act(h)
        if self.lrn is not None:              # LRN espera (N, C, ...)
            h = self.lrn(h.unsqueeze(-1)).squeeze(-1)
        if self.drop is not None:
            h = self.drop(h)
        if self.residual:
            h = h + (self.proy(x) if self.proy is not None else x)
        return h


class Preproceso(nn.Module):
    """Preprocesado fijo (no se entrena), ajustado solo con las fotos de
    entrenamiento: estandarización por píxel y/o proyección PCA.
    Va dentro del modelo para que al predecir el test se aplique igual."""

    def __init__(self, media, escala, proy=None):
        super().__init__()
        self.register_buffer("media", media)
        self.register_buffer("escala", escala)
        self.register_buffer("proy", proy if proy is not None else torch.empty(0))
        self.d_out = proy.shape[1] if proy is not None else len(media)

    def forward(self, x):
        x = (x - self.media) / self.escala
        return x @ self.proy if self.proy.numel() else x


def ajustar_preproceso(cfg, Xtr):
    if not cfg["estandarizar"] and not cfg["pca"]:
        return None
    media = Xtr.mean(0)
    escala = Xtr.std(0).clamp_min(0.02) if cfg["estandarizar"] else torch.ones_like(media)
    proy = None
    if cfg["pca"]:
        Z = (Xtr - media) / escala
        _, S, Vt = torch.linalg.svd(Z, full_matrices=False)
        k = cfg["pca"]
        proy = Vt[:k].T                                  # 5600 x k
        if cfg["pca_blanqueo"]:                          # cada componente con varianza 1
            proy = proy / (S[:k] / math.sqrt(len(Xtr) - 1))
    return Preproceso(media, escala, proy)


class MLP(nn.Module):
    def __init__(self, ocultas, act="sigmoid", bn=True, residual=True,
                 dropout=0.0, lrn=0, residual_proy=True, lrn_alpha=1e-4,
                 d_in=ALTO * ANCHO, d_out=K, pre=None, dropout_entrada=0.0):
        super().__init__()
        self.pre = pre
        self.drop_entrada = nn.Dropout(dropout_entrada) if dropout_entrada > 0 else None
        if pre is not None:
            d_in = pre.d_out
        dims = [d_in] + list(ocultas)
        acts = act if isinstance(act, (list, tuple)) else [act] * len(ocultas)
        assert len(acts) >= len(ocultas)
        self.capas = nn.ModuleList(
            CapaFC(dims[i], dims[i + 1], acts[i], bn, residual, dropout, lrn,
                   residual_proy, lrn_alpha)
            for i in range(len(ocultas)))
        self.salida = nn.Linear(dims[-1], d_out)

    def forward(self, x):
        if self.pre is not None:
            x = self.pre(x)
        if self.drop_entrada is not None:
            x = self.drop_entrada(x)
        for capa in self.capas:
            x = capa(x)
        return self.salida(x)          # logits; softmax en la pérdida


# ---------------------------------------------------------------------------
# Data augmentation (sobre el batch, en [0, 1])
# ---------------------------------------------------------------------------

FILAS = torch.arange(ALTO)
COLUMNAS = torch.arange(ANCHO)


def desplazar(x, max_px, gen):
    """Desplaza cada imagen hasta max_px píxeles en vertical y horizontal.
    Equivale a torch.roll por imagen (lo que sale por un borde entra por el otro)."""
    B = len(x)
    img = x.view(B, ALTO, ANCHO)
    d = torch.randint(-max_px, max_px + 1, (B, 2), generator=gen)
    f = (FILAS[None, :] - d[:, :1]) % ALTO          # (B, ALTO)
    c = (COLUMNAS[None, :] - d[:, 1:]) % ANCHO      # (B, ANCHO)
    out = img[torch.arange(B)[:, None, None], f[:, :, None], c[:, None, :]]
    return out.reshape(B, -1)


def cutout(x, lado, prob, gen):
    """Tapa con negro un cuadrado de lado `lado` en posición aleatoria
    (como RandomBlankSquare del assessment DeeperIntoPytorch)."""
    B = len(x)
    aplica = torch.rand(B, generator=gen) < prob
    cy = torch.randint(0, ALTO, (B,), generator=gen)
    cx = torch.randint(0, ANCHO, (B,), generator=gen)
    en_f = (FILAS[None, :] >= cy[:, None] - lado // 2) & (FILAS[None, :] < cy[:, None] + lado // 2)
    en_c = (COLUMNAS[None, :] >= cx[:, None] - lado // 2) & (COLUMNAS[None, :] < cx[:, None] + lado // 2)
    tapa = en_f[:, :, None] & en_c[:, None, :] & aplica[:, None, None]
    return x.view(B, ALTO, ANCHO).masked_fill(tapa, 0.0).reshape(B, -1)


def girar_y_escalar(x, max_grados, max_zoom, gen, max_estirar=0.0):
    """Gira cada imagen un ángulo aleatorio (hasta ±max_grados) y la escala
    (zoom de 1 ± max_zoom). Las esquinas que quedan vacías se rellenan con el
    píxel del borde."""
    B = len(x)
    ang = (torch.rand(B, generator=gen) * 2 - 1) * max_grados * math.pi / 180
    zoom = 1 + (torch.rand(B, generator=gen) * 2 - 1) * max_zoom
    esc = 1 / zoom                       # muestrear una zona más pequeña = acercar
    # estirar: el ancho y el alto cambian en sentidos opuestos (cara más ancha o más alargada)
    e = 1 + (torch.rand(B, generator=gen) * 2 - 1) * max_estirar if max_estirar > 0 else torch.ones(B)
    ex, ey = esc / e, esc * e
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = ex * torch.cos(ang)
    theta[:, 0, 1] = -ey * torch.sin(ang)
    theta[:, 1, 0] = ex * torch.sin(ang)
    theta[:, 1, 1] = ey * torch.cos(ang)
    img = x.view(B, 1, ALTO, ANCHO)
    rejilla = F.affine_grid(theta, img.shape, align_corners=False)
    out = F.grid_sample(img, rejilla, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out.reshape(B, -1)


def girar_fijo(x, grados):
    """Gira todas las imágenes el mismo ángulo (para las copias fijas)."""
    B = len(x)
    a = torch.tensor(grados * math.pi / 180)
    theta = torch.tensor([[torch.cos(a), -torch.sin(a), 0.0],
                          [torch.sin(a), torch.cos(a), 0.0]]).expand(B, 2, 3)
    img = x.view(B, 1, ALTO, ANCHO)
    rejilla = F.affine_grid(theta, img.shape, align_corners=False)
    return F.grid_sample(img, rejilla, mode="bilinear", padding_mode="border",
                         align_corners=False).reshape(B, -1)


def ampliar_con_copias(X, Y, cfg, semilla):
    """Augmentation offline: antes de entrenar añade copias fijas de cada foto
    (giradas los ángulos de cfg["copias_giros"], en los dos sentidos) y, si se
    pide, una versión con cutout de cada una (incluida la original)."""
    if not cfg["copias_giros"] and not cfg["copias_cutout"]:
        return X, Y
    xs = [X]
    for g in cfg["copias_giros"]:
        xs += [girar_fijo(X, g), girar_fijo(X, -g)]
    if cfg["copias_cutout"]:
        gen = torch.Generator().manual_seed(1000 + semilla)
        xs += [cutout(x, cfg["copias_cutout"], 1.0, gen) for x in list(xs)]
    return torch.cat(xs), Y.repeat(len(xs))


def ruido(x, sigma, gen):
    """Ruido gaussiano: x + N(0, sigma^2), distinto en cada batch."""
    return (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)


def beta(alpha, gen):
    # muestra de una Beta(alpha, alpha) con el generador fijado
    g1 = torch._standard_gamma(torch.tensor([alpha]), generator=gen)
    g2 = torch._standard_gamma(torch.tensor([alpha]), generator=gen)
    return (g1 / (g1 + g2)).item()


def mixup(x, t, alpha, gen):
    lam = beta(alpha, gen)
    perm = torch.randperm(len(x), generator=gen)
    return lam * x + (1 - lam) * x[perm], lam * t + (1 - lam) * t[perm]


def cutmix(x, t, alpha, gen):
    lam = beta(alpha, gen)
    perm = torch.randperm(len(x), generator=gen)
    h = int(ALTO * math.sqrt(1 - lam))
    w = int(ANCHO * math.sqrt(1 - lam))
    cy = torch.randint(0, ALTO, (1,), generator=gen).item()
    cx = torch.randint(0, ANCHO, (1,), generator=gen).item()
    y0, y1 = max(0, cy - h // 2), min(ALTO, cy + h // 2)
    x0, x1 = max(0, cx - w // 2), min(ANCHO, cx + w // 2)
    img = x.view(-1, ALTO, ANCHO).clone()
    img[:, y0:y1, x0:x1] = x.view(-1, ALTO, ANCHO)[perm, y0:y1, x0:x1]
    lam = 1 - (y1 - y0) * (x1 - x0) / (ALTO * ANCHO)   # proporción real
    return img.view(len(x), -1), lam * t + (1 - lam) * t[perm]


# ---------------------------------------------------------------------------
# Métricas de la competición
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluar(modelo, X, Y):
    modelo.eval()
    logits = modelo(X)
    logp = F.log_softmax(logits, dim=1)
    acc = (logits.argmax(1) == Y).float().mean().item()
    top3 = (logits.topk(3, dim=1).indices == Y[:, None]).any(1).float().mean().item()
    m2 = -logp[torch.arange(len(Y)), Y].mean().item()          # NLL
    return {"acc": acc, "top3": top3, "M1": 0.7 * acc + 0.3 * top3, "M2": m2}


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

BASE = dict(
    ocultas=[128, 128, 128, 128], act="sigmoid", bn=True, residual=True,
    dropout=0.0, lrn=0, lrn_alpha=1e-4, residual_proy=True,
    lr=0.01, momentum=0.9, weight_decay=0.0, wd_en_bn=False,
    batch=32, epocas=200,
    scheduler="multistep", hitos=[100, 160], gamma=0.1, calentamiento=0,
    desplazamiento=3, cutout_lado=0, cutout_prob=0.5,
    giro=0.0, zoom=0.0, ruido=0.0, estirar=0.0, brillo=0.0, contraste=0.0,
    dropout_entrada=0.0, espejo=0.0,
    copias_giros=[], copias_cutout=0,   # augmentation offline (copias fijas)
    mixup_alpha=0.0, cutmix_alpha=0.0, prob_mezcla=1.0,
    label_smoothing=0.0,
    preentreno_epocas=0,
    estandarizar=False, pca=0, pca_blanqueo=True,
    fotos_por_persona=0,           # 0 = todas las fotos de entrenamiento del reparto
)


def fijar_semilla(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def crear_optimizador(modelo, cfg):
    # sin weight decay en los parámetros de batch norm (salvo que se pida)
    con, sin = [], []
    for nombre, p in modelo.named_parameters():
        (sin if (".bn." in nombre and not cfg["wd_en_bn"]) else con).append(p)
    grupos = [{"params": con, "weight_decay": cfg["weight_decay"]},
              {"params": sin, "weight_decay": 0.0}]
    return torch.optim.SGD(grupos, lr=cfg["lr"], momentum=cfg["momentum"])


def factor_lr(it, it_por_epoca, cfg):
    """Multiplicador del lr en la iteración `it` (el lr cambia en cada iteración).
    - multistep: x gamma en cada hito (épocas)
    - cosine: baja del lr inicial a 0 siguiendo un coseno
    Ambos con calentamiento lineal opcional durante las primeras épocas."""
    epoca = it / it_por_epoca
    total = cfg["epocas"]
    cal = cfg["calentamiento"]
    if cal > 0 and epoca < cal:
        return 0.01 + 0.99 * epoca / cal
    if cfg["scheduler"] == "multistep":
        return cfg["gamma"] ** sum(epoca >= h for h in cfg["hitos"])
    if cfg["scheduler"] == "cosine":
        avance = (epoca - cal) / max(1e-8, total - cal)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, avance)))
    if cfg["scheduler"] == "constante":
        return 1.0
    raise ValueError(cfg["scheduler"])


def batch_aumentado(xb, yb, cfg, gen):
    t = F.one_hot(yb, K).float()
    if cfg["espejo"] > 0:                # espejo horizontal con probabilidad cfg["espejo"]
        voltear = torch.rand(len(xb), generator=gen) < cfg["espejo"]
        img = xb.view(-1, ALTO, ANCHO)
        xb = torch.where(voltear[:, None, None], img.flip(2), img).reshape(len(xb), -1)
    if cfg["giro"] > 0 or cfg["zoom"] > 0 or cfg["estirar"] > 0:
        xb = girar_y_escalar(xb, cfg["giro"], cfg["zoom"], gen, cfg["estirar"])
    if cfg["desplazamiento"] > 0:
        xb = desplazar(xb, cfg["desplazamiento"], gen)
    if cfg["cutout_lado"] > 0:
        xb = cutout(xb, cfg["cutout_lado"], cfg["cutout_prob"], gen)
    if cfg["ruido"] > 0:
        xb = ruido(xb, cfg["ruido"], gen)
    if cfg["brillo"] > 0:                # cada foto x factor en [1 - b, 1 + b]
        f = 1 + (torch.rand(len(xb), 1, generator=gen) * 2 - 1) * cfg["brillo"]
        xb = (xb * f).clamp(0, 1)
    if cfg["contraste"] > 0:             # aleja o acerca cada píxel a la media de su foto
        c = 1 + (torch.rand(len(xb), 1, generator=gen) * 2 - 1) * cfg["contraste"]
        m = xb.mean(1, keepdim=True)
        xb = ((xb - m) * c + m).clamp(0, 1)
    opciones = []
    if cfg["mixup_alpha"] > 0:
        opciones.append("mixup")
    if cfg["cutmix_alpha"] > 0:
        opciones.append("cutmix")
    if opciones and torch.rand(1, generator=gen).item() < cfg["prob_mezcla"]:
        # si están las dos, se elige una al azar en cada batch
        op = opciones[torch.randint(len(opciones), (1,), generator=gen).item()]
        if op == "mixup":
            xb, t = mixup(xb, t, cfg["mixup_alpha"], gen)
        else:
            xb, t = cutmix(xb, t, cfg["cutmix_alpha"], gen)
    return xb, t


def perdida(logits, t, eps):
    # entropía cruzada con objetivos suaves; label smoothing reparte eps
    t = (1 - eps) * t + eps / K
    return -(t * F.log_softmax(logits, dim=1)).sum(1).mean()


def entrenar_epocas(modelo, Xtr, Ytr, cfg, epocas, gen, Xval=None, Yval=None,
                    curva=None):
    opt = crear_optimizador(modelo, cfg)
    n = len(Xtr)
    it_por_epoca = math.ceil(n / cfg["batch"])
    sub = dict(cfg, epocas=epocas)
    it = 0
    for ep in range(epocas):
        modelo.train()
        orden = torch.randperm(n, generator=gen)
        suma, cuenta = 0.0, 0
        for i in range(0, n, cfg["batch"]):
            idx = orden[i:i + cfg["batch"]]
            xb, t = batch_aumentado(Xtr[idx], Ytr[idx], cfg, gen)
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * factor_lr(it, it_por_epoca, sub)
            loss = perdida(modelo(xb), t, cfg["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            it += 1
            suma += loss.item() * len(idx)
            cuenta += len(idx)
        if curva is not None:
            fila = {"epoca": ep + 1, "loss_train": suma / cuenta}
            if Xval is not None:
                fila.update(evaluar(modelo, Xval, Yval))
            curva.append(fila)
        if not math.isfinite(suma):
            break
    return modelo


def crear_modelo(cfg, ocultas=None, pre=None):
    return MLP(ocultas or cfg["ocultas"], cfg["act"], cfg["bn"], cfg["residual"],
               cfg["dropout"], cfg["lrn"], cfg["residual_proy"], cfg["lrn_alpha"],
               pre=copy.deepcopy(pre), dropout_entrada=cfg.get("dropout_entrada", 0.0))


def entrenar(cfg, Xtr, Ytr, semilla, Xval=None, Yval=None):
    """Entrena un modelo desde cero y devuelve (modelo, curva por época)."""
    fijar_semilla(semilla)
    gen = torch.Generator().manual_seed(semilla)
    curva = []
    Xtr, Ytr = ampliar_con_copias(Xtr, Ytr, cfg, semilla)
    pre = ajustar_preproceso(cfg, Xtr)
    if cfg["preentreno_epocas"] > 0:
        # preentrenamiento supervisado por capas: se entrena una red de 1 capa,
        # se le añade otra (conservando las ya entrenadas) y así hasta la última.
        modelo = None
        for L in range(1, len(cfg["ocultas"])):
            nuevo = crear_modelo(cfg, cfg["ocultas"][:L], pre)
            if modelo is not None:
                for i in range(L - 1):
                    nuevo.capas[i].load_state_dict(modelo.capas[i].state_dict())
            fase = dict(cfg, scheduler="constante", calentamiento=0)
            modelo = entrenar_epocas(nuevo, Xtr, Ytr, fase, cfg["preentreno_epocas"], gen)
        final = crear_modelo(cfg, pre=pre)
        for i in range(len(cfg["ocultas"]) - 1):
            final.capas[i].load_state_dict(modelo.capas[i].state_dict())
        modelo = final
    else:
        modelo = crear_modelo(cfg, pre=pre)
    entrenar_epocas(modelo, Xtr, Ytr, cfg, cfg["epocas"], gen, Xval, Yval, curva)
    return modelo, curva


# ---------------------------------------------------------------------------
# Protocolos de evaluación
# ---------------------------------------------------------------------------

SEMILLAS_HOLDOUT = [0, 1, 2]
SEMILLA_CV = 0


def unidades(protocolo):
    """(pliegue, semilla) que se entrenan en cada protocolo.
    holdout: solo la parte 0 como validación, con 3 semillas.
    cv:      las 5 partes como validación, con una semilla."""
    if protocolo == "holdout":
        return [(0, s) for s in SEMILLAS_HOLDOUT]
    if protocolo == "cv":
        return [(k, SEMILLA_CV) for k in range(5)]
    if protocolo == "diario":
        return [(k, 42) for k in range(6)]
    if protocolo == "cv2":
        return [(k, s) for k in range(5) for s in range(2)]
    if protocolo == "cv_semillas":
        return [(k, s) for k in range(5) for s in range(5)]
    raise ValueError(protocolo)


def pliegues_diario(Y):
    """Las 6 divisiones del diario del grupo (StratifiedKFold, shuffle,
    random_state=0 sobre las 240 fotos). Solo para comprobar que este código
    reproduce sus resultados."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(6, shuffle=True, random_state=0)
    return list(skf.split(np.zeros(len(Y)), Y.numpy()))


_DATOS = {}


def _iniciar_trabajador(carpeta_datos):
    torch.set_num_threads(1)            # un hilo por proceso: van en paralelo
    _DATOS["X"], _DATOS["Y"] = cargar_datos(carpeta_datos)


def un_entrenamiento(tarea):
    """Entrena una configuración en un pliegue con una semilla."""
    ronda, nombre, cambios, protocolo, k, s = tarea
    X, Y = _DATOS["X"], _DATOS["Y"]
    cfg = dict(BASE, **cambios)
    pliegues = pliegues_diario(Y) if protocolo == "diario" else repartos(Y)[2]
    tr, val = pliegues[k]
    if cfg["fotos_por_persona"]:
        # se quedan las fotos de las primeras n partes de entrenamiento
        parte = asignar_partes(Y.numpy(), 6, SEMILLA_REPARTO)
        usadas = [p for p in range(5) if p != k][:cfg["fotos_por_persona"]]
        tr = tr[np.isin(parte[tr], usadas)]
    t0 = time.time()
    modelo, curva = entrenar(cfg, X[tr], Y[tr], s, X[val], Y[val])
    modelo.eval()
    with torch.no_grad():
        probs = F.softmax(modelo(X[val]), 1).numpy()
    final = curva[-1]
    m2s = [c.get("M2", float("nan")) for c in curva]
    fila = {"ronda": ronda, "config": nombre, "protocolo": protocolo,
            "pliegue": k, "semilla": s, "epocas_hechas": len(curva),
            "acc": final.get("acc", float("nan")),
            "top3": final.get("top3", float("nan")),
            "M1": final.get("M1", float("nan")),
            "M2": final.get("M2", float("nan")),
            "mejor_epoca_M2": int(np.argmin(m2s)) + 1 if all(map(math.isfinite, m2s)) else -1,
            "segundos": round(time.time() - t0, 1),
            "cambios": json.dumps(cambios)}
    return fila, curva, (probs, val)


def ejecutar_ronda(ronda, protocolos, carpeta_datos, carpeta_res, procesos):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ruta = os.path.join(carpeta_res, f"ronda_{ronda}.csv")
    hechas = set()
    if os.path.exists(ruta):                 # permite continuar una ronda cortada
        import pandas as pd
        d = pd.read_csv(ruta, sep=";")
        hechas = set(zip(d.config, d.protocolo, d.pliegue, d.semilla))
    tareas = [(ronda, nombre, cambios, prot, k, s)
              for nombre, cambios in RONDAS[ronda].items()
              for prot in protocolos
              for k, s in unidades(prot)
              if (nombre, prot, k, s) not in hechas]
    print(f"ronda {ronda}: {len(tareas)} entrenamientos", flush=True)
    with ProcessPoolExecutor(procesos, initializer=_iniciar_trabajador,
                             initargs=(carpeta_datos,)) as ex:
        futuros = [ex.submit(un_entrenamiento, t) for t in tareas]
        for i, fut in enumerate(as_completed(futuros), 1):
            fila, curva, (probs, val) = fut.result()
            guardar_fila(fila, ruta)
            nombre_run = f"{ronda}__{fila['config']}__{fila['protocolo']}__p{fila['pliegue']}_s{fila['semilla']}"
            os.makedirs(os.path.join(carpeta_res, "probs"), exist_ok=True)
            np.savez(os.path.join(carpeta_res, "probs", nombre_run + ".npz"), P=probs, idx=val)
            guardar_curva(curva, os.path.join(
                carpeta_res, "curvas",
                f"{ronda}__{fila['config']}__{fila['protocolo']}__p{fila['pliegue']}_s{fila['semilla']}.json"))
            print(f"{i}/{len(tareas)} {fila['config']} {fila['protocolo']} "
                  f"p{fila['pliegue']} s{fila['semilla']} M2={fila['M2']:.3f}", flush=True)


def guardar_fila(fila, ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", encoding="utf-8") as f:
        if nuevo:
            f.write(";".join(fila.keys()) + "\n")
        f.write(";".join(str(v) for v in fila.values()) + "\n")


def guardar_curva(curva, ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(curva, f)


# ---------------------------------------------------------------------------
# Rondas de experimentos: cada técnica se añade sola al modelo base
# ---------------------------------------------------------------------------

RONDAS = {
    # comprobación: el modelo elegido en el diario, con sus mismas divisiones
    "R": {
        "base_sigmoid": {},
        "base_relu": {"act": "relu"},
    },
    "A": {
        "base": {},
        # label smoothing
        "ls_0.05": {"label_smoothing": 0.05},
        "ls_0.1": {"label_smoothing": 0.1},
        "ls_0.2": {"label_smoothing": 0.2},
        # mixup y cutmix
        "mixup_0.2": {"mixup_alpha": 0.2},
        "mixup_0.4": {"mixup_alpha": 0.4},
        "cutmix_1.0": {"cutmix_alpha": 1.0},
        "mixup0.2+cutmix1.0": {"mixup_alpha": 0.2, "cutmix_alpha": 1.0},
        # cutout
        "cutout_16": {"cutout_lado": 16},
        "cutout_24": {"cutout_lado": 24},
        # dropout
        "dropout_0.1": {"dropout": 0.1},
        "dropout_0.3": {"dropout": 0.3},
        # local response normalization
        "lrn_5": {"lrn": 5},
        # weight decay (sin aplicarlo a batch norm)
        "wd_1e-4": {"weight_decay": 1e-4},
        "wd_5e-4": {"weight_decay": 5e-4},
        # lr 0.1 -> 0.01 -> 0.001 y lr que cambia en cada iteración
        "lr0.1_multistep": {"lr": 0.1},
        "lr0.1_cal5_multistep": {"lr": 0.1, "calentamiento": 5},
        "lr0.1_cal5_cosine": {"lr": 0.1, "calentamiento": 5, "scheduler": "cosine"},
        "lr0.01_cal5_cosine": {"lr": 0.01, "calentamiento": 5, "scheduler": "cosine"},
        # preentrenamiento supervisado por capas
        "preentreno_20": {"preentreno_epocas": 20},
    },
    # ronda B: arreglar lr 0.1 (la proyección residual de la primera capa
    # diverge), LRN con un alpha que sí actúa y weight decay más fuerte
    "B": {
        "base": {},
        "sin_proy": {"residual_proy": False},
        "sin_proy_lr0.1_multistep": {"residual_proy": False, "lr": 0.1},
        "sin_proy_lr0.1_cal5_cosine": {"residual_proy": False, "lr": 0.1,
                                        "calentamiento": 5, "scheduler": "cosine"},
        "sin_residual": {"residual": False},
        "sin_residual_lr0.1_multistep": {"residual": False, "lr": 0.1},
        "lrn_5_alpha1": {"lrn": 5, "lrn_alpha": 1.0},
        "lrn_5_alpha5": {"lrn": 5, "lrn_alpha": 5.0},
        "wd_1e-3": {"weight_decay": 1e-3},
        "wd_5e-3": {"weight_decay": 5e-3},
    },
    # ronda C: preprocesado (estandarización, PCA) y curva de aprendizaje
    "C": {
        "base": {},
        "estandarizar": {"estandarizar": True},
        "pca_50": {"pca": 50},
        "pca_100": {"pca": 100},
        "pca_150": {"pca": 150},
        "pca_100_sin_blanqueo": {"pca": 100, "pca_blanqueo": False},
        "fotos_2": {"fotos_por_persona": 2},
        "fotos_3": {"fotos_por_persona": 3},
    },
    # ronda D: más data augmentation, sola y combinada (también con label smoothing)
    "D": {
        "base": {},
        "giro_3": {"giro": 3},
        "giro_5": {"giro": 5},
        "zoom_0.05": {"zoom": 0.05},
        "zoom_0.10": {"zoom": 0.10},
        "ruido_0.02": {"ruido": 0.02},
        "ruido_0.05": {"ruido": 0.05},
        "cutout_8_p0.3": {"cutout_lado": 8, "cutout_prob": 0.3},
        "cutout_8_p0.5": {"cutout_lado": 8, "cutout_prob": 0.5},
        "cutout_12_p0.3": {"cutout_lado": 12, "cutout_prob": 0.3},
        "ls_0.02": {"label_smoothing": 0.02},
        "giro5+zoom5": {"giro": 5, "zoom": 0.05},
        "giro5+zoom5+ruido2": {"giro": 5, "zoom": 0.05, "ruido": 0.02},
        "giro5+zoom5+cut8": {"giro": 5, "zoom": 0.05, "cutout_lado": 8, "cutout_prob": 0.3},
        "todo_suave": {"giro": 3, "zoom": 0.05, "ruido": 0.02, "cutout_lado": 8, "cutout_prob": 0.3},
        "todo": {"giro": 5, "zoom": 0.10, "ruido": 0.02, "cutout_lado": 8, "cutout_prob": 0.3},
        "todo_suave+ls0.02": {"giro": 3, "zoom": 0.05, "ruido": 0.02, "cutout_lado": 8,
                              "cutout_prob": 0.3, "label_smoothing": 0.02},
        "todo_suave+ls0.05": {"giro": 3, "zoom": 0.05, "ruido": 0.02, "cutout_lado": 8,
                              "cutout_prob": 0.3, "label_smoothing": 0.05},
        "giro5+zoom5+ls0.05": {"giro": 5, "zoom": 0.05, "label_smoothing": 0.05},
        "todo_suave+mixup0.2": {"giro": 3, "zoom": 0.05, "ruido": 0.02, "cutout_lado": 8,
                                "cutout_prob": 0.3, "mixup_alpha": 0.2},
        "todo_suave_300ep": {"giro": 3, "zoom": 0.05, "ruido": 0.02, "cutout_lado": 8,
                             "cutout_prob": 0.3, "epocas": 300, "hitos": [150, 240]},
    },
    # ronda E: afinar giro y zoom (los que ganan en la ronda D) y probar 256 x 4
    "E": {
        "base": {},
        "giro5+zoom10": {"giro": 5, "zoom": 0.10},
        "giro7+zoom10": {"giro": 7, "zoom": 0.10},
        "giro10+zoom10": {"giro": 10, "zoom": 0.10},
        "giro5+zoom15": {"giro": 5, "zoom": 0.15},
        "giro7+zoom15": {"giro": 7, "zoom": 0.15},
        "giro5+zoom10+desp2": {"giro": 5, "zoom": 0.10, "desplazamiento": 2},
        "giro5+zoom10_256x4": {"giro": 5, "zoom": 0.10, "ocultas": [256, 256, 256, 256]},
        "todo": {"giro": 5, "zoom": 0.10, "ruido": 0.02, "cutout_lado": 8, "cutout_prob": 0.3},
    },
    # ronda F: la referencia ("base") pasa a ser el mejor modelo de la ronda E
    # (giros ±7° + zoom ±10 %). Copias fijas (augmentation offline), giros más
    # grandes y 256 x 4. Con copias, las épocas se reducen para dar el mismo
    # número de pasos de entrenamiento que la referencia (200 épocas).
    "F": {
        "base": {"giro": 7, "zoom": 0.10},
        "giro15+zoom10": {"giro": 15, "zoom": 0.10},
        "giro20+zoom10": {"giro": 20, "zoom": 0.10},
        "giro7+zoom10_256x4": {"giro": 7, "zoom": 0.10, "ocultas": [256, 256, 256, 256]},
        # 7 versiones por foto: original y giros ±2°, ±5°, ±10°
        "copias7": {"copias_giros": [2, 5, 10], "epocas": 29, "hitos": [14, 23]},
        "copias7_doble": {"copias_giros": [2, 5, 10], "epocas": 57, "hitos": [29, 46]},
        # 14 versiones: las 7 anteriores y cada una con un cutout de 12 px
        "copias14_cutout": {"copias_giros": [2, 5, 10], "copias_cutout": 12,
                            "epocas": 15, "hitos": [7, 12]},
        # copias fijas y además giro y zoom aleatorios en cada batch
        "copias7+giro7+zoom10": {"copias_giros": [2, 5, 10], "giro": 7, "zoom": 0.10,
                                 "epocas": 29, "hitos": [14, 23]},
    },
    # ronda G: arquitectura y activación con la augmentation nueva
    "G": {
        "base": {"giro": 7, "zoom": 0.10},
        "64x4": {"giro": 7, "zoom": 0.10, "ocultas": [64] * 4},
        "256x4": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4},
        "512x4": {"giro": 7, "zoom": 0.10, "ocultas": [512] * 4},
        "128x3": {"giro": 7, "zoom": 0.10, "ocultas": [128] * 3},
        "128x6": {"giro": 7, "zoom": 0.10, "ocultas": [128] * 6},
        "256x3": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 3},
        "512x2": {"giro": 7, "zoom": 0.10, "ocultas": [512] * 2},
        "1024-512-256": {"giro": 7, "zoom": 0.10, "ocultas": [1024, 512, 256]},
        "relu": {"giro": 7, "zoom": 0.10, "act": "relu"},
        "tanh": {"giro": 7, "zoom": 0.10, "act": "tanh"},
        "256x4_dropout0.1": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "dropout": 0.1},
        "256x4_dropout0.2": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "dropout": 0.2},
        "512x4_dropout0.2": {"giro": 7, "zoom": 0.10, "ocultas": [512] * 4, "dropout": 0.2},
        "512x4_wd1e-3": {"giro": 7, "zoom": 0.10, "ocultas": [512] * 4, "weight_decay": 1e-3},
        "300ep": {"giro": 7, "zoom": 0.10, "epocas": 300, "hitos": [150, 240]},
        "256x4_300ep": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "epocas": 300, "hitos": [150, 240]},
    },
    # ronda H: optimización con la augmentation nueva (128 x 4 y 256 x 4)
    "H": {
        "base": {"giro": 7, "zoom": 0.10},
        "lr0.005": {"giro": 7, "zoom": 0.10, "lr": 0.005},
        "lr0.02": {"giro": 7, "zoom": 0.10, "lr": 0.02},
        "batch16": {"giro": 7, "zoom": 0.10, "batch": 16},
        "batch64": {"giro": 7, "zoom": 0.10, "batch": 64},
        "momentum0.95": {"giro": 7, "zoom": 0.10, "momentum": 0.95},
        "hitos120_170": {"giro": 7, "zoom": 0.10, "hitos": [120, 170]},
        "cal5_cosine": {"giro": 7, "zoom": 0.10, "calentamiento": 5, "scheduler": "cosine"},
        "desp4": {"giro": 7, "zoom": 0.10, "desplazamiento": 4},
        "giro10+zoom10": {"giro": 10, "zoom": 0.10},
        "256x4_giro10": {"giro": 10, "zoom": 0.10, "ocultas": [256] * 4},
        "256x4_cal5_cosine": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "calentamiento": 5, "scheduler": "cosine"},
    },
    # ronda J: más variantes de augmentation sobre la referencia y dropout en la entrada
    "J": {
        "base": {"giro": 7, "zoom": 0.10},
        "estirar0.05": {"giro": 7, "zoom": 0.10, "estirar": 0.05},
        "estirar0.10": {"giro": 7, "zoom": 0.10, "estirar": 0.10},
        "brillo0.05": {"giro": 7, "zoom": 0.10, "brillo": 0.05},
        "brillo0.10": {"giro": 7, "zoom": 0.10, "brillo": 0.10},
        "contraste0.10": {"giro": 7, "zoom": 0.10, "contraste": 0.10},
        "contraste0.20": {"giro": 7, "zoom": 0.10, "contraste": 0.20},
        "dropout_entrada0.1": {"giro": 7, "zoom": 0.10, "dropout_entrada": 0.1},
        "dropout_entrada0.2": {"giro": 7, "zoom": 0.10, "dropout_entrada": 0.2},
        "256x4_dropout_entrada0.2": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "dropout_entrada": 0.2},
        "estirar0.05+contraste0.10": {"giro": 7, "zoom": 0.10, "estirar": 0.05, "contraste": 0.10},
    },
    # ronda K: espejo con poca probabilidad y primera capa más ancha
    "K": {
        "base": {"giro": 7, "zoom": 0.10},
        "espejo0.1": {"giro": 7, "zoom": 0.10, "espejo": 0.1},
        "espejo0.2": {"giro": 7, "zoom": 0.10, "espejo": 0.2},
        "espejo0.5": {"giro": 7, "zoom": 0.10, "espejo": 0.5},
        "256x4_espejo0.2": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "espejo": 0.2},
        "512-128-128-128": {"giro": 7, "zoom": 0.10, "ocultas": [512, 128, 128, 128]},
        "256-128-128-128": {"giro": 7, "zoom": 0.10, "ocultas": [256, 128, 128, 128]},
        "1024-128-128-128": {"giro": 7, "zoom": 0.10, "ocultas": [1024, 128, 128, 128]},
        "512-256-256-256": {"giro": 7, "zoom": 0.10, "ocultas": [512, 256, 256, 256]},
    },
    # ronda L: una sola red. Activación distinta por capa y espejo con poca probabilidad
    "L": {
        "base": {"giro": 7, "zoom": 0.10},
        "relu,relu,sigmoid,sigmoid": {"giro": 7, "zoom": 0.10, "act": ["relu", "relu", "sigmoid", "sigmoid"]},
        "sigmoid,sigmoid,relu,relu": {"giro": 7, "zoom": 0.10, "act": ["sigmoid", "sigmoid", "relu", "relu"]},
        "relu,sigmoid,sigmoid,sigmoid": {"giro": 7, "zoom": 0.10, "act": ["relu", "sigmoid", "sigmoid", "sigmoid"]},
        "sigmoid,sigmoid,sigmoid,relu": {"giro": 7, "zoom": 0.10, "act": ["sigmoid", "sigmoid", "sigmoid", "relu"]},
        "tanh,tanh,sigmoid,sigmoid": {"giro": 7, "zoom": 0.10, "act": ["tanh", "tanh", "sigmoid", "sigmoid"]},
        "espejo0.05": {"giro": 7, "zoom": 0.10, "espejo": 0.05},
        "256x4_espejo0.05": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "espejo": 0.05},
        "256x4_espejo0.1": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "espejo": 0.1},
        "256x4_espejo0.2_300ep": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "espejo": 0.2,
                                  "epocas": 300, "hitos": [150, 240]},
    },
    # ronda M: plan B por si no se permiten conexiones residuales (todas sin residuales)
    "M": {
        "base": {"giro": 7, "zoom": 0.10},
        "nr_128x4_lr0.01": {"giro": 7, "zoom": 0.10, "residual": False},
        "nr_128x4_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1},
        "nr_128x4_lr0.05": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.05},
        "nr_128x4_lr0.1_cal5_cosine": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "calentamiento": 5, "scheduler": "cosine"},
        "nr_128x4_relu_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "act": "relu"},
        "nr_128x4_relu_lr0.01": {"giro": 7, "zoom": 0.10, "residual": False, "act": "relu"},
        "nr_256x3_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [256] * 3},
        "nr_256x2_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [256] * 2},
        "nr_512x2_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [512] * 2},
        "nr_512x1_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [512]},
        "nr_1024x1_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [1024]},
        "nr_512x2_lr0.01": {"giro": 7, "zoom": 0.10, "residual": False, "ocultas": [512] * 2},
        "nr_256x2_relu_lr0.1": {"giro": 7, "zoom": 0.10, "residual": False, "lr": 0.1, "ocultas": [256] * 2, "act": "relu"},
    },
    # ronda N: más profundidad y entrenamientos mucho más largos (bajadas del lr al 50 % y al 80 %)
    "N": {
        "base": {"giro": 7, "zoom": 0.10},
        "128x8": {"giro": 7, "zoom": 0.10, "ocultas": [128] * 8},
        "128x12": {"giro": 7, "zoom": 0.10, "ocultas": [128] * 12},
        "256x8": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 8},
        "400ep": {"giro": 7, "zoom": 0.10, "epocas": 400, "hitos": [200, 320]},
        "600ep": {"giro": 7, "zoom": 0.10, "epocas": 600, "hitos": [300, 480]},
        "128x8_400ep": {"giro": 7, "zoom": 0.10, "ocultas": [128] * 8, "epocas": 400, "hitos": [200, 320]},
        "256x4_600ep": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "epocas": 600, "hitos": [300, 480]},
        "600ep_giro10_zoom15": {"giro": 10, "zoom": 0.15, "epocas": 600, "hitos": [300, 480]},
    },
    # confirmación del espejo suave con 5 semillas por pliegue
    "O_semillas": {
        "base": {"giro": 7, "zoom": 0.10},
        "espejo0.05": {"giro": 7, "zoom": 0.10, "espejo": 0.05},
        "256x4_espejo0.05": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4, "espejo": 0.05},
    },
    # media de varias redes: 5 semillas en cada pliegue con la augmentation nueva
    "I_semillas": {
        "base": {"giro": 7, "zoom": 0.10},
        "256x4": {"giro": 7, "zoom": 0.10, "ocultas": [256] * 4},
    },
    # media de varias redes: el modelo base con 5 semillas en cada pliegue
    "C_semillas": {
        "base": {},
    },
}


def resumen(carpeta_res, ronda):
    import pandas as pd
    df = pd.read_csv(os.path.join(carpeta_res, f"ronda_{ronda}.csv"), sep=";")
    salida = []
    for prot, d in df.groupby("protocolo"):
        base = d[d.config == "base"].set_index(["pliegue", "semilla"])
        for cfg, g in d.groupby("config", sort=False):
            g = g.set_index(["pliegue", "semilla"])
            comun = g.index.intersection(base.index)
            dm2 = g.loc[comun, "M2"] - base.loc[comun, "M2"]
            dm1 = g.loc[comun, "M1"] - base.loc[comun, "M1"]
            salida.append({"protocolo": prot, "config": cfg,
                           "acc": g.acc.mean(), "M1": g.M1.mean(),
                           "M2": g.M2.mean(), "M2_sd": g.M2.std(),
                           "dM1": dm1.mean(), "dM2": dm2.mean(),
                           "gana_M2": f"{int((dm2 < 0).sum())}/{len(comun)}",
                           "mejor_epoca": g.mejor_epoca_M2.mean(),
                           "n": len(g)})
    return pd.DataFrame(salida)


# ---------------------------------------------------------------------------
# Modelo final: test interno, entrenamiento con las 240 fotos y predicción
# ---------------------------------------------------------------------------

def config_por_nombre(nombre):
    for ronda in RONDAS.values():
        if nombre in ronda:
            return dict(BASE, **ronda[nombre])
    raise KeyError(nombre)


def probabilidades(modelos, X):
    """Media de las probabilidades de uno o varios modelos."""
    P = 0
    for m in modelos:
        m.eval()
        with torch.no_grad():
            P = P + F.softmax(m(X), 1)
    return P / len(modelos)


def evaluar_test_interno(nombre, semillas, carpeta_datos):
    """Entrena con las 200 fotos de desarrollo y mide UNA vez en las 40 del
    test interno (1 foto por persona que no se ha usado en ninguna ronda)."""
    X, Y = cargar_datos(carpeta_datos)
    dev, test, _ = repartos(Y)
    cfg = config_por_nombre(nombre)
    modelos = [entrenar(cfg, X[dev], Y[dev], s)[0] for s in semillas]
    filas = []
    for s, m in zip(semillas, modelos):
        filas.append(dict(modelo=f"{nombre} semilla {s}", **evaluar_probs(probabilidades([m], X[test]), Y[test])))
    if len(modelos) > 1:
        filas.append(dict(modelo=f"{nombre} media de {len(modelos)}", **evaluar_probs(probabilidades(modelos, X[test]), Y[test])))
    return filas


def evaluar_probs(P, Y):
    acc = (P.argmax(1) == Y).float().mean().item()
    top3 = (P.topk(3, 1).indices == Y[:, None]).any(1).float().mean().item()
    m2 = -P[torch.arange(len(Y)), Y].clamp_min(1e-12).log().mean().item()
    return {"acc": acc, "top3": top3, "M1": 0.7 * acc + 0.3 * top3, "M2": m2}


def entrenar_final(nombre, semillas, carpeta_datos, carpeta_modelos):
    """Entrena la configuración con las 240 fotos y guarda los pesos."""
    X, Y = cargar_datos(carpeta_datos)
    cfg = config_por_nombre(nombre)
    os.makedirs(carpeta_modelos, exist_ok=True)
    rutas = []
    for s in semillas:
        modelo, _ = entrenar(cfg, X, Y, s)
        ruta = os.path.join(carpeta_modelos, f"{nombre}__s{s}.pt")
        torch.save({"config": cfg, "semilla": s, "nombre": nombre,
                    "pesos": modelo.state_dict()}, ruta)
        rutas.append(ruta)
    return rutas


def cargar_modelo(ruta):
    d = torch.load(ruta, weights_only=False)
    cfg = d["config"]
    pre = None
    if cfg["estandarizar"] or cfg["pca"]:
        # los buffers del preprocesado se rellenan al cargar los pesos
        n = len(d["pesos"]["pre.media"])
        proy = d["pesos"]["pre.proy"]
        pre = Preproceso(torch.zeros(n), torch.ones(n), proy if proy.numel() else None)
    modelo = crear_modelo(cfg, pre=pre)
    modelo.load_state_dict(d["pesos"])
    modelo.eval()
    return modelo


def predecir(rutas_modelos, ruta_X_test, grupo, carpeta_salida="."):
    """Genera predictions_group_<n>.npz con la clave Y (n_test x 40)."""
    X = np.load(ruta_X_test)
    X = X[X.files[0]]
    assert X.ndim == 2 and X.shape[1] == ALTO * ANCHO, X.shape
    X = torch.tensor(X, dtype=torch.float32) / 255.0      # mismo preprocesado
    modelos = [cargar_modelo(r) for r in rutas_modelos]
    P = probabilidades(modelos, X).double().numpy()
    P = np.clip(P, 1e-6, None)                             # ninguna probabilidad 0
    P = P / P.sum(1, keepdims=True)                        # cada fila suma 1
    assert P.shape == (len(X), K)
    assert np.all(P > 0) and np.allclose(P.sum(1), 1.0)
    ruta = os.path.join(carpeta_salida, f"predictions_group_{grupo}.npz")
    np.savez(ruta, Y=P)
    comprobado = np.load(ruta)["Y"]                       # se relee para comprobarlo
    assert comprobado.shape == (len(X), K) and np.allclose(comprobado.sum(1), 1)
    return ruta, P


# ---------------------------------------------------------------------------
# Entrega en Codabench: el modelo en ONNX (preprocesado y softmax dentro)
# ---------------------------------------------------------------------------

class ModeloEntrega(nn.Module):
    """Recibe los píxeles tal como vienen (n x 5600, 0-255) y devuelve
    n x 40 probabilidades. El /255 y el softmax van dentro del modelo."""

    def __init__(self, modelo):
        super().__init__()
        self.modelo = modelo

    def forward(self, x):
        x = x.float() / 255.0                      # mismo preprocesado que al entrenar
        p = F.softmax(self.modelo(x), dim=1)
        p = p.clamp_min(1e-7)                       # nunca probabilidad 0 (M2 infinita)
        return p / p.sum(dim=1, keepdim=True)       # cada fila suma 1


def exportar_onnx(ruta_pt, ruta_onnx="modelo.onnx"):
    """Carga un modelo guardado con --final y lo exporta a ONNX."""
    entrega = ModeloEntrega(cargar_modelo(ruta_pt)).eval()
    ejemplo = torch.zeros(2, ALTO * ANCHO, dtype=torch.float32)
    torch.onnx.export(entrega, (ejemplo,), ruta_onnx, input_names=["X"], output_names=["probabilidades"],
                      dynamic_axes={"X": {0: "n"}, "probabilidades": {0: "n"}}, dynamo=False)
    return ruta_onnx


def comprobar_onnx(ruta_onnx, carpeta_datos, ruta_pt=None):
    """Ejecuta el ONNX con onnxruntime sobre X_train, como haría la plataforma:
    comprueba el formato de salida, calcula M1 y M2 y, si se da el .pt,
    compara con PyTorch."""
    import onnxruntime as ort
    X = np.load(os.path.join(carpeta_datos, "X_train.npz"))["X"].astype(np.float32)
    Y = np.load(os.path.join(carpeta_datos, "Y_train.npz"))["Y"]
    ses = ort.InferenceSession(ruta_onnx, providers=["CPUExecutionProvider"])
    P = ses.run(None, {ses.get_inputs()[0].name: X})[0]
    assert P.shape == (len(X), K), P.shape
    assert np.all(P > 0) and np.all(P <= 1) and np.allclose(P.sum(1), 1, atol=1e-5)
    m = evaluar_probs(torch.tensor(P), torch.tensor(Y))
    if ruta_pt:
        ref = ModeloEntrega(cargar_modelo(ruta_pt)).eval()(torch.tensor(X)).detach().numpy()
        m["dif_max_con_pytorch"] = float(np.abs(ref - P).max())
    return m


def empaquetar_zip(ruta_onnx, ruta_zip="entrega.zip"):
    """ZIP con un único archivo llamado modelo.onnx, sin carpetas."""
    import zipfile
    with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ruta_onnx, arcname="modelo.onnx")
    with zipfile.ZipFile(ruta_zip) as z:
        assert z.namelist() == ["modelo.onnx"], z.namelist()
    return ruta_zip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default=".")
    ap.add_argument("--resultados", default="resultados")
    ap.add_argument("--ronda")
    ap.add_argument("--protocolos", default="holdout,cv")
    ap.add_argument("--resumen")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--test_interno", help="nombre de la configuración")
    ap.add_argument("--final", help="nombre de la configuración a entrenar con las 240 fotos")
    ap.add_argument("--semillas", default="0")
    ap.add_argument("--modelos", default="modelos")
    ap.add_argument("--predecir", nargs="*", help="rutas de los .pt a promediar")
    ap.add_argument("--X_test", default="X_test.npz")
    ap.add_argument("--grupo", default="N")
    ap.add_argument("--onnx", help="ruta del .pt a exportar a modelo.onnx (y entrega.zip)")
    a = ap.parse_args()
    semillas = [int(x) for x in a.semillas.split(",")]
    if a.test_interno:
        for f in evaluar_test_interno(a.test_interno, semillas, a.datos):
            print(f)
    if a.final:
        print(entrenar_final(a.final, semillas, a.datos, a.modelos))
    if a.predecir:
        ruta, P = predecir(a.predecir, a.X_test, a.grupo)
        print("guardado", ruta, P.shape)
    if a.onnx:
        ruta = exportar_onnx(a.onnx, "modelo.onnx")
        print("comprobación con onnxruntime sobre X_train:", comprobar_onnx(ruta, a.datos, a.onnx))
        print("zip para Codabench:", empaquetar_zip(ruta, "entrega.zip"))
    if a.ronda:
        ejecutar_ronda(a.ronda, a.protocolos.split(","), a.datos, a.resultados, a.procesos)
    if a.resumen:
        print(resumen(a.resultados, a.resumen).to_string())
