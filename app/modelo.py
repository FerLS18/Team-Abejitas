"""Carga los modelos entrenados en Kaggle y predice mapas WRF-like a 3 km.

Modelo del envío final (notebook_v3_limpio): mezcla 0.55 x U-Net (11 lags) + 0.45 x Net4 (9 lags), humedad recortada a [0, 100].
- models/net4_*.pt : pesos (state_dict) de cada Net4      - models/unet_*.pt : pesos de cada U-Net
- models/modelo_aux.npz : rejillas, relieve, normalización (mu_x, sd_x) y climatología (clim, anom_sd)
Si no hay net4_*.pt ni unet_*.pt, usa el modelo anterior (models/modelo_ensemble.pt)."""
import glob
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """Misma red del starter. GRID y DEM no son pesos: se calculan desde los datos auxiliares."""
    def __init__(self, grid, dem, w=64):
        super().__init__()
        self.register_buffer('GRID', grid, persistent=False)
        self.register_buffer('DEM', dem, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, 4, 1))

    def forward(self, x, h, doy=None):            # x: (B,3,17,13,4), h: (B,) hora UTC
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.GRID.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class Res(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.n = nn.GroupNorm(8, w)
        self.c1 = nn.Conv2d(w, w, 3, padding=1); self.c2 = nn.Conv2d(w, w, 3, padding=1)
    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(self.n(x)))))


class Net3(nn.Module):
    """Modelo V2: usa horas futuras del GFS (nT frames) y ve los campos interpolados a 3 km."""
    def __init__(self, grid, dem, nT, w=96, nres=3):
        super().__init__()
        self.register_buffer('GRID', grid, persistent=False)
        self.register_buffer('DEM', dem, persistent=False)
        self.nT = nT
        self.enc = nn.Sequential(nn.Conv2d(nT * 4 + 2, w, 3, padding=1), nn.GELU(), Res(w), Res(w))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec_in = nn.Conv2d(w + nT * 4 + 9, w, 3, padding=1)
        self.dec = nn.Sequential(nn.GELU(), *[Res(w) for _ in range(nres)], nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h, doy=None):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, self.nT * 4, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        g = self.GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        raw = F.grid_sample(x, g, align_corners=True)
        z = torch.cat([f, raw, self.DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(self.dec_in(z)).permute(0, 2, 3, 1)


class ResD(nn.Module):
    """Bloque residual con dilatación (Net4)."""
    def __init__(s, w, d=1):
        super().__init__()
        s.n = nn.GroupNorm(8, w)
        s.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d); s.c2 = nn.Conv2d(w, w, 3, padding=1)
    def forward(s, x):
        return x + s.c2(F.gelu(s.c1(F.gelu(s.n(x)))))


class Net4(nn.Module):
    """Net4 del envío final (config 6: FiLM por hora + convoluciones dilatadas, 9 lags). Igual a la del notebook."""
    def __init__(self, grid, dem, nT=9, w=96, dil=(1, 2, 4, 8, 1)):
        super().__init__()
        self.register_buffer('GRID', grid, persistent=False)
        self.register_buffer('DEM', dem, persistent=False)
        self.nT = nT
        self.enc = nn.Sequential(nn.Conv2d(nT * 4 + 2, w, 3, padding=1), nn.GELU(), ResD(w), ResD(w))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec_in = nn.Conv2d(w + nT * 4 + 1 + 8, w, 3, padding=1)
        self.film = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 2 * w))
        self.blocks = nn.ModuleList([ResD(w, d) for d in dil])
        self.out = nn.Sequential(nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h, doy=None):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, self.nT * 4, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
        f = self.enc(torch.cat([x, hh[..., None, None].expand(B, 2, 17, 13)], 1))
        g = self.GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        raw = F.grid_sample(x, g, align_corners=True)
        z = self.dec_in(torch.cat([f, raw, self.DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1))
        har = torch.cat([hh, torch.sin(2 * ang)[:, None], torch.cos(2 * ang)[:, None],
                         torch.sin(3 * ang)[:, None], torch.cos(3 * ang)[:, None]], 1)
        gam, bet = self.film(har).chunk(2, 1)
        z = z * (1 + gam[..., None, None]) + bet[..., None, None]
        for b in self.blocks:
            z = b(z)
        return self.out(z).permute(0, 2, 3, 1)


class SEBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(w, w // 4, 1), nn.GELU(), nn.Conv2d(w // 4, w, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, d=1):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, in_c), nn.GELU(), nn.Conv2d(in_c, out_c, 3, padding=d, dilation=d),
                                 nn.GroupNorm(8, out_c), nn.GELU(), nn.Conv2d(out_c, out_c, 3, padding=1), SEBlock(out_c))
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
    def forward(self, x):
        return self.skip(x) + self.net(x)


class UNetWeather(nn.Module):
    """U-Net con SE del envío final (11 lags con interpolación, día del año). Igual a la del notebook."""
    def __init__(self, grid, phys, nT=11, w=96):
        super().__init__()
        self.register_buffer('GRID', grid, persistent=False)
        self.register_buffer('PHYS', phys, persistent=False)
        self.nT = nT
        self.gfs_enc = nn.Sequential(nn.Conv2d(nT * 4 + 4, w, 3, padding=1), ConvBlock(w, w))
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
        g = self.GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        raw = F.grid_sample(x, g, align_corners=True)
        x1 = self.e1(self.in_conv(torch.cat([f, raw, self.PHYS.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)))
        x2 = self.d1(F.avg_pool2d(x1, 2))
        x3 = self.bot(F.avg_pool2d(x2, 2))
        u2 = self.u2(torch.cat([F.interpolate(x3, size=x2.shape[-2:], mode='bilinear', align_corners=True), x2], 1))
        u1 = self.u1(torch.cat([F.interpolate(u2, size=x1.shape[-2:], mode='bilinear', align_corners=True), x1], 1))
        har = torch.cat([t_feats, torch.sin(2 * ang_h)[:, None], torch.cos(2 * ang_h)[:, None]], 1)
        gam, bet = self.film(har).chunk(2, 1)
        u1 = u1 * (1 + gam[..., None, None]) + bet[..., None, None]
        return self.out(u1).permute(0, 2, 3, 1)


LAGS_NET4 = [6, 3, 2, 1, 0, -1, -2, -3, -6]
LAGS_UNET = [12, 6, 3, 2, 1, 0, -1, -2, -3, -6, -12]
PESO_UNET, PESO_NET4 = 0.55, 0.45          # mezcla del envío final


def _fisica(dem, wlat, wlon):
    d = (dem - dem.mean()) / dem.std()
    gy_, gx_ = np.gradient(d)
    lat_g, lon_g = np.meshgrid((wlat - wlat.mean()) / wlat.std(), (wlon - wlon.mean()) / wlon.std(), indexing='ij')
    return torch.tensor(np.stack([d, gx_, gy_, np.hypot(gx_, gy_), lat_g, lon_g]).astype(np.float32))[None]


def _pesos(ruta):
    """Lee pesos en modo seguro (solo tensores). Acepta un state_dict o una lista de ellos."""
    obj = torch.load(ruta, map_location='cpu', weights_only=True)
    return list(obj) if isinstance(obj, (list, tuple)) else [obj]


def cargar(carpeta_modelos):
    aux = np.load(os.path.join(carpeta_modelos, 'modelo_aux.npz'))
    glat, glon, wlat, wlon = aux['gfs_lats'], aux['gfs_lons'], aux['wrf_lats'], aux['wrf_lons']
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
    dem = aux['dem']
    dem_t = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32)[None, None]
    cfg = json.loads(str(aux['cfg'])) if 'cfg' in aux.files else {'FUT': 0}

    # Configuración del envío (si viene en modelo_aux: {"net4": {...}, "unet": {...}, "blend": [peso_unet, peso_net4]})
    c4, cu = cfg.get('net4', {}), cfg.get('unet', {})
    lags4, lagsu = c4.get('lags', LAGS_NET4), cu.get('lags', LAGS_UNET)
    peso_u, peso_4 = cfg.get('blend', [PESO_UNET, PESO_NET4])
    phys = _fisica(dem, wlat, wlon)
    fabricas = {
        'unet': lambda: UNetWeather(grid, phys, len(lagsu), cu.get('w', 96)),
        'net4': lambda: Net4(grid, dem_t, len(lags4), c4.get('w', 96), tuple(c4.get('dil', (1, 2, 4, 8, 1)))),
    }
    if cfg.get('FUT', 0) > 0:
        lags_v = cfg.get('LAGS', [2, 1, 0])
        fabricas['net'] = lambda: Net3(grid, dem_t, len(lags_v), cfg.get('W3', 96), cfg.get('NRES', 3))
    else:
        lags_v = cfg.get('LAGS', [2, 1, 0])
        fabricas['net'] = lambda: Net(grid, dem_t)

    def tipo(sd):
        """Reconoce la red por sus pesos: U-Net (gfs_enc), Net4 (film) o la red anterior."""
        return 'unet' if any(k.startswith('gfs_enc') for k in sd) else 'net4' if any(k.startswith('film') for k in sd) else 'net'

    redes_por_tipo = {'unet': [], 'net4': [], 'net': []}
    rutas = sorted(glob.glob(os.path.join(carpeta_modelos, 'unet_*.pt'))) + sorted(glob.glob(os.path.join(carpeta_modelos, 'net4_*.pt')))
    ens = os.path.join(carpeta_modelos, 'modelo_ensemble.pt')
    if os.path.exists(ens):
        rutas.append(ens)
    for r_ in rutas:
        for sd in _pesos(r_):
            k = tipo(sd)
            m = fabricas[k](); m.load_state_dict(sd); m.eval(); redes_por_tipo[k].append(m)

    grupos = []
    if redes_por_tipo['unet']:
        grupos.append(dict(nombre='U-Net', lags=lagsu, interp=True, peso=peso_u, redes=redes_por_tipo['unet']))
    if redes_por_tipo['net4']:
        grupos.append(dict(nombre='Net4', lags=lags4, interp=False, peso=peso_4, redes=redes_por_tipo['net4']))
    if not grupos:                                                     # modelo anterior (starter / V2)
        grupos.append(dict(nombre='Net', lags=lags_v, interp=False, peso=1.0, redes=redes_por_tipo['net']))
    if not grupos[0]['redes']:
        raise FileNotFoundError(f'No hay pesos del modelo en {carpeta_modelos} (modelo_ensemble.pt, net4_*.pt o unet_*.pt).')
    redes = [m for g in grupos for m in g['redes']]
    descripcion = ' + '.join(f"{len(g['redes'])} {g['nombre']}" for g in grupos)
    return dict(grupos=grupos, redes=redes, n_redes=len(redes), descripcion=descripcion, lags=grupos[0]['lags'], cfg=cfg,
                mu_x=aux['mu_x'], sd_x=aux['sd_x'], anom_sd=aux['anom_sd'], clim=aux['clim'],
                dem=dem, glat=glat, glon=glon, wlat=wlat, wlon=wlon)


def ventanas(X, t, lags=(2, 1, 0)):
    """X: (n,17,13,4) horas consecutivas del GFS; t: 'YYYYMMDDHH'.
    Devuelve (n,len(lags),17,13,4). lag>0 = hora pasada, lag<0 = hora futura. Si falta una hora usa la actual."""
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def ventanas_interp(X, t, lags=LAGS_UNET):
    """Como ventanas(), pero las horas que faltan dentro del rango se interpolan en el tiempo (U-Net del envío)."""
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    full_idx = pd.date_range(ts.min(), ts.max(), freq='1h')
    df_full = pd.DataFrame(X.reshape(len(X), -1), index=ts).reindex(full_idx).interpolate(method='time').bfill().ffill()
    pos = {k: i for i, k in enumerate(df_full.index)}
    arr = df_full.values.reshape(len(df_full), *X.shape[1:]).astype(np.float32)
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            tt = k - pd.Timedelta(hours=lag)
            out[i, j] = arr[pos[tt]] if tt in pos else X[i]
    return out


def predecir_con_dispersion(M, X, t, idx=None, bs=32):
    """Media (mezcla del envío) y desviación entre todas las redes para las horas idx (por defecto todas).
    X: (n,17,13,4) [RH %, T K, U m/s, V m/s]; t: 'YYYYMMDDHH'. Salidas: dos arreglos (len(idx),70,35,4). Fila 0 = sur."""
    X = X.astype(np.float32)
    h = np.array([int(k[-2:]) for k in t])
    doy = pd.to_datetime(t, format='%Y%m%d%H').dayofyear.values.astype(np.float32)
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    CL = torch.tensor(M['clim'], dtype=torch.float32); AS = torch.tensor(M['anom_sd'], dtype=torch.float32)
    mezcla, todas, peso_total = 0.0, [], 0.0
    for g in M['grupos']:
        W = (ventanas_interp if g['interp'] else ventanas)(X, t, g['lags'])
        preds = []
        with torch.no_grad():
            for s in range(0, len(idx), bs):
                ii = idx[s:s + bs]
                x = torch.tensor((W[ii] - M['mu_x']) / M['sd_x'], dtype=torch.float32)
                hh = torch.tensor(h[ii], dtype=torch.long); dd = torch.tensor(doy[ii])
                preds.append(torch.stack([CL[hh] + r(x, hh.float(), dd) * AS for r in g['redes']]).numpy())
        p = np.concatenate(preds, axis=1)                    # (n_redes, len(idx), 70, 35, 4)
        mezcla = mezcla + g['peso'] * p.mean(0); peso_total += g['peso']; todas.append(p)
    media = mezcla / peso_total
    media[..., 0] = np.clip(media[..., 0], 0.0, 100.0)       # humedad relativa física, como en el envío
    return media.astype(np.float32), np.concatenate(todas, 0).std(0).astype(np.float32)


def predecir(M, X, t, bs=32):
    """GFS (n,17,13,4) -> WRF-like (n,70,35,4), con la mezcla del envío. Fila 0 = sur."""
    return predecir_con_dispersion(M, X, t, None, bs)[0]
