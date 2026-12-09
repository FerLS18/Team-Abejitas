# ============================================================================
# NOTEBOOK LIMPIO · pipeline que generó submission_v3.csv (LB 0.48744)
#
#   5 x Net4 (config 6: film + dilatadas + EMA + loss RMSE, 9 lags, 40 épocas)
#   4 x U-Net con SE (11 lags con interpolación, doy, 45 épocas)
#   blend = 0.55 * U-Net + 0.45 * Net4, RH recortada a [0, 100]
#
# Pegar CADA bloque "# ===== CELDA n" en una celda distinta, en orden.
# Inputs del notebook: la competencia. GPU T4/P100 activada.
# Cada modelo se guarda en models/ al terminar y se SALTA si ya existe,
# así que si se cae la sesión puedes volver a correr y continúa donde quedó.
# Haz "Save Version -> Save & Run All" o descarga models/ antes de cerrar.
# Tiempo total aprox: ~1 h (Net4) + ~46 min (U-Net) en una T4.
# ============================================================================


# ===== CELDA 1 · Imports, datos, horas, ventanas, grilla ====================
import glob, os, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('dispositivo:', dev)

def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'**/{name}', recursive=True)
    assert hits, f'No encuentro {name}'
    return hits[0]

tr, te, st = np.load(find('train.npz')), np.load(find('test.npz')), np.load(find('static.npz'))
Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
Xte, tte = te['X'], te['times'].astype(str)
dem = st['dem']
VARS = ['RH', 'T', 'U', 'V']
hour = lambda t: np.array([int(k[-2:]) for k in t])
def to_t(a): return torch.tensor(a, dtype=torch.float32, device=dev)

# Ventanas para Net4 (9 lags; si falta una hora se repite la actual)
LAGS = [6, 3, 2, 1, 0, -1, -2, -3, -6]
def windows_f(X, t, lags=LAGS):
    ts = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out
Wtr3, Wte3 = windows_f(Xtr, ttr), windows_f(Xte, tte)

# Ventanas para la U-Net (11 lags, huecos rellenados por interpolación temporal)
LAGS_V3 = [12, 6, 3, 2, 1, 0, -1, -2, -3, -6, -12]
def windows_interp(X, t, lags=LAGS_V3):
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    full_idx = pd.date_range(ts.min(), ts.max(), freq='1h')
    flat = X.reshape(len(X), -1)
    df_full = pd.DataFrame(flat, index=ts).reindex(full_idx).interpolate(method='time').bfill().ffill()
    pos = {k: i for i, k in enumerate(df_full.index)}
    arr_full = df_full.values.reshape(len(df_full), *X.shape[1:]).astype(np.float32)
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            tt = k - pd.Timedelta(hours=lag)
            out[i, j] = arr_full[pos[tt]] if tt in pos else X[i]
    return out
Wtr_v3, Wte_v3 = windows_interp(Xtr, ttr), windows_interp(Xte, tte)
print('ventanas Net4:', Wtr3.shape, Wte3.shape, '· ventanas U-Net:', Wtr_v3.shape, Wte_v3.shape)

# Grilla GFS -> WRF (para grid_sample) y relieve
glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
DEM = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32, device=dev)[None, None]

# Normalización y climatología (con TODOS los datos, como en v3)
def climatology(Y, t):
    h = hour(t); return np.stack([Y[h == k].mean(0) for k in range(24)])

todo = np.arange(len(ttr))
MU = Xtr.mean((0, 1, 2)); SD = Xtr.std((0, 1, 2))
_clim = climatology(Ytr, ttr)
_asd = (Ytr - _clim[hour(ttr)]).std((0, 1, 2))
CLIM3, ASD3 = to_t(_clim), to_t(_asd)
os.makedirs('models', exist_ok=True)


# ===== CELDA 2 · Net4 (config 6) ===========================================
class ResD(nn.Module):
    def __init__(s, w, d=1):
        super().__init__()
        s.n = nn.GroupNorm(8, w)
        s.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d); s.c2 = nn.Conv2d(w, w, 3, padding=1)
    def forward(s, x): return x + s.c2(F.gelu(s.c1(F.gelu(s.n(x)))))

class Net4(nn.Module):
    def __init__(self, nT, w, dil):
        super().__init__()
        self.nT = nT
        self.enc = nn.Sequential(nn.Conv2d(nT * 4 + 2, w, 3, padding=1), nn.GELU(), ResD(w), ResD(w))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec_in = nn.Conv2d(w + nT * 4 + 1 + 8, w, 3, padding=1)
        self.film = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 2 * w))
        self.blocks = nn.ModuleList([ResD(w, d) for d in dil])
        self.out = nn.Sequential(nn.GELU(), nn.Conv2d(w, 4, 1))
    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, self.nT * 4, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
        f = self.enc(torch.cat([x, hh[..., None, None].expand(B, 2, 17, 13)], 1))
        g = GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        raw = F.grid_sample(x, g, align_corners=True)
        z = self.dec_in(torch.cat([f, raw, DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1))
        har = torch.cat([hh, torch.sin(2*ang)[:, None], torch.cos(2*ang)[:, None],
                         torch.sin(3*ang)[:, None], torch.cos(3*ang)[:, None]], 1)
        gam, bet = self.film(har).chunk(2, 1)
        z = z * (1 + gam[..., None, None]) + bet[..., None, None]
        for b in self.blocks: z = b(z)
        return self.out(z).permute(0, 2, 3, 1)

def prep3(W, t):
    return to_t((W - MU) / SD), torch.tensor(hour(t), dtype=torch.long, device=dev)

def predict3(m, W, t, bs=128):
    m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(W), bs):
            x, h = prep3(W[s:s+bs], t[s:s+bs])
            out.append((CLIM3[h] + m(x, h.float()) * ASD3).cpu().numpy())
    return np.concatenate(out)

DIL = (1, 2, 4, 8, 1)
def train4(seed, idx, epochs, w=96):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net4(len(LAGS), w, DIL).to(dev); ema = copy.deepcopy(m)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * int(np.ceil(len(idx) / 32)))
    idx = idx.copy(); step = 0
    for ep in range(epochs):
        m.train(); np.random.shuffle(idx)
        for s in range(0, len(idx), 32):
            b = idx[s:s+32]
            x, h = prep3(Wtr3[b], ttr[b])
            y = (to_t(Ytr[b]) - CLIM3[h]) / ASD3
            e = (m(x, h.float()) - y) ** 2
            loss = e.mean((0, 1, 2)).add(1e-6).sqrt().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            d = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), m.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        if (ep + 1) % 10 == 0: print(f'   época {ep+1}/{epochs}')
    return ema


# ===== CELDA 3 · Entrenar las 5 Net4 (guarda cada una) ======================
K_FIN, EP_FIN = 5, 40
for k in range(K_FIN):
    path = f'models/Pnet_{k}.npy'
    if os.path.exists(path): print('ya existe', path); continue
    t0 = time.time()
    m = train4(700 + k, todo, EP_FIN)
    np.save(path, predict3(m, Wte3, tte))
    print(f'Net4 {k+1}/{K_FIN} lista · {time.time()-t0:.0f}s')
P_net = np.mean([np.load(f'models/Pnet_{k}.npy') for k in range(K_FIN)], 0)
np.save('models/P_test.npy', P_net)           # mismo nombre que usaba tu notebook original
print('P_net:', P_net.shape, bool(np.isfinite(P_net).all()))


# ===== CELDA 4 · Definición de la U-Net ====================================
def static_physics(dem, wlat, wlon):
    d = (dem - dem.mean()) / dem.std()
    gy_, gx_ = np.gradient(d)
    lat_g, lon_g = np.meshgrid((wlat - wlat.mean()) / wlat.std(), (wlon - wlon.mean()) / wlon.std(), indexing='ij')
    feats = np.stack([d, gx_, gy_, np.hypot(gx_, gy_), lat_g, lon_g]).astype(np.float32)
    return to_t(feats)[None]
PHYS = static_physics(dem, wlat, wlon)

class SEBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(w, w // 4, 1), nn.GELU(),
                                nn.Conv2d(w // 4, w, 1), nn.Sigmoid())
    def forward(self, x): return x * self.fc(x)

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, d=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, in_c), nn.GELU(),
            nn.Conv2d(in_c, out_c, 3, padding=d, dilation=d),
            nn.GroupNorm(8, out_c), nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            SEBlock(out_c))
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
    def forward(self, x): return self.skip(x) + self.net(x)

class UNetWeather(nn.Module):
    def __init__(self, nT, w=96):
        super().__init__()
        self.nT = nT
        in_gfs = nT * 4 + 4
        self.gfs_enc = nn.Sequential(nn.Conv2d(in_gfs, w, 3, padding=1), ConvBlock(w, w))
        self.static = nn.Parameter(torch.zeros(1, 12, 70, 35))
        self.in_conv = nn.Conv2d(w + nT * 4 + 6 + 12, w, 3, padding=1)
        self.e1 = ConvBlock(w, w, d=1)
        self.d1 = ConvBlock(w, w * 2, d=2)
        self.bot = nn.Sequential(ConvBlock(w * 2, w * 2, d=2), ConvBlock(w * 2, w * 2, d=4))
        self.u2 = ConvBlock(w * 4, w)
        self.u1 = ConvBlock(w * 2, w)
        self.film = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 2 * w))
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, 4, 1))
    def forward(self, x, h, doy):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, self.nT * 4, 17, 13)
        ang_h = 2 * np.pi * h / 24.0
        ang_d = 2 * np.pi * doy / 365.0
        t_feats = torch.stack([torch.sin(ang_h), torch.cos(ang_h), torch.sin(ang_d), torch.cos(ang_d)], 1)
        f = self.gfs_enc(torch.cat([x, t_feats[..., None, None].expand(B, 4, 17, 13)], 1))
        g = GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        raw = F.grid_sample(x, g, align_corners=True)
        x1 = self.e1(self.in_conv(torch.cat([f, raw, PHYS.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)))
        x2 = self.d1(F.avg_pool2d(x1, 2))
        x3 = self.bot(F.avg_pool2d(x2, 2))
        u2 = self.u2(torch.cat([F.interpolate(x3, size=x2.shape[-2:], mode='bilinear', align_corners=True), x2], 1))
        u1 = self.u1(torch.cat([F.interpolate(u2, size=x1.shape[-2:], mode='bilinear', align_corners=True), x1], 1))
        har = torch.cat([t_feats, torch.sin(2 * ang_h)[:, None], torch.cos(2 * ang_h)[:, None]], 1)
        gam, bet = self.film(har).chunk(2, 1)
        u1 = u1 * (1 + gam[..., None, None]) + bet[..., None, None]
        return self.out(u1).permute(0, 2, 3, 1)

doy_tr = pd.to_datetime(ttr, format='%Y%m%d%H').dayofyear.values
doy_te = pd.to_datetime(tte, format='%Y%m%d%H').dayofyear.values
sample_weights = np.linspace(0.6, 1.4, len(ttr)).astype(np.float32)    # más peso a lo reciente

def train_unet(seed, idx, epochs=45, w=96):
    torch.manual_seed(seed); np.random.seed(seed)
    m = UNetWeather(len(LAGS_V3), w=w).to(dev)
    ema = copy.deepcopy(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=epochs * int(np.ceil(len(idx) / 32)))
    idx = idx.copy(); step = 0
    for ep in range(epochs):
        m.train(); np.random.shuffle(idx)
        for s in range(0, len(idx), 32):
            b = idx[s:s+32]
            x = to_t((Wtr_v3[b] - MU) / SD)
            h = torch.tensor(hour(ttr[b]), dtype=torch.long, device=dev)
            d = torch.tensor(doy_tr[b], dtype=torch.float32, device=dev)
            sw = to_t(sample_weights[b])[:, None, None, None]
            y = (to_t(Ytr[b]) - CLIM3[h]) / ASD3
            pred = m(x, h.float(), d)
            e = ((pred - y) ** 2) * sw
            loss_rmse = e.mean((0, 1, 2)).add(1e-6).sqrt().mean()
            loss_grad = F.l1_loss(pred[:, 1:] - pred[:, :-1], y[:, 1:] - y[:, :-1]) + \
                        F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], y[:, :, 1:] - y[:, :, :-1])
            loss = loss_rmse + 0.08 * loss_grad
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            decay = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), m.parameters()):
                    pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        if (ep + 1) % 15 == 0: print(f'   época {ep+1}/{epochs}')
    return ema

def predict_unet(m, W, t, doy, bs=128):
    m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(W), bs):
            x = to_t((W[s:s+bs] - MU) / SD)
            h = torch.tensor(hour(t[s:s+bs]), dtype=torch.long, device=dev)
            d = torch.tensor(doy[s:s+bs], dtype=torch.float32, device=dev)
            out.append((CLIM3[h] + m(x, h.float(), d) * ASD3).cpu().numpy())
    return np.concatenate(out)


# ===== CELDA 5 · Entrenar las 4 U-Net (guarda cada una) ====================
K_UNET = 4
for k in range(K_UNET):
    path = f'models/Punet_{k}.npy'
    if os.path.exists(path): print('ya existe', path); continue
    t0 = time.time()
    um = train_unet(900 + k, todo, epochs=45, w=96)
    np.save(path, predict_unet(um, Wte_v3, tte, doy_te))
    print(f'UNet {k+1}/{K_UNET} lista · {time.time()-t0:.0f}s')
P_unet = np.mean([np.load(f'models/Punet_{k}.npy') for k in range(K_UNET)], 0)
np.save('models/P_unet_v3.npy', P_unet)


# ===== CELDA 6 · Blend 55/45 + submission ==================================
P_blend = 0.55 * P_unet + 0.45 * P_net
P_blend[..., 0] = np.clip(P_blend[..., 0], 0.0, 100.0)     # humedad relativa física
np.save('models/P_blend_v3.npy', P_blend)

sample = pd.read_csv(find('sample_submission.csv'))
pos = {k: i for i, k in enumerate(tte)}
parts = sample['id'].str.split('_', expand=True)
ti = parts[0].map(pos).values; r = parts[1].astype(int).values; c = parts[2].astype(int).values
sub = pd.DataFrame({'id': sample['id']})
for k, v in enumerate(VARS):
    sub[v] = P_blend[ti, r, c, k].round(3)
assert sub[VARS].notna().all().all(), 'Hay NaN'
sub.to_csv('submission_v3.csv', index=False)
print('Listo submission_v3.csv:', sub.shape)
