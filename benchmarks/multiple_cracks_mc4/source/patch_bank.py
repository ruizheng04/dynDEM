import hashlib, json
import numpy as np
import torch
from torch import nn

import scipy.sparse as sp

K = 5
WIDTHS = ((4, 32), (32, 32), (32, 32))
R_DEFAULT = 3.5e-4
GRID_STRIDE = 3.5e-4
WIDTH_OUT = 32
NCOL = 2 * WIDTH_OUT


class ChebyLayer(nn.Module):


    def __init__(self, n, m, k=K):
        super().__init__()
        self.k = k
        self.coefficients = nn.Parameter(torch.empty(n, m, k))
        self.bias = nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.coefficients, std=(n * k) ** -0.5)

    def forward(self, x):
        z = torch.tanh(x)
        previous = torch.ones_like(z)
        current = z
        out = torch.matmul(current, self.coefficients[:, :, 0])
        for kk in range(2, self.k + 1):
            previous, current = current, 2 * z * current - previous
            out = out + torch.matmul(current, self.coefficients[:, :, kk - 1])
        return out + self.bias


class PatchNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.hidden = nn.Sequential(*[ChebyLayer(n, m) for n, m in WIDTHS])
            self.head = nn.Linear(WIDTH_OUT, WIDTH_OUT, bias=False)
            nn.init.normal_(self.head.weight, std=(WIDTH_OUT * K) ** -0.5)

    def features(self, X):
        return torch.tanh(self.head(self.hidden(X)))


def patch_nodes(points, centre, R):
    rel = points - centre
    r = np.hypot(rel[:, 0], rel[:, 1])
    nodes = np.flatnonzero(r < R)
    xr, yr = rel[nodes, 0] / R, rel[nodes, 1] / R
    s = r[nodes] / R
    bump = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3
    X = np.column_stack((xr, yr, xr ** 2, yr ** 2))
    return nodes, X, bump


class NeuralPatchBank:
    def __init__(self, points, fixed, cfg, device='cpu'):
        self.points = np.asarray(points, float)
        self.fixed = np.sort(np.asarray(fixed, int))
        self.cfg = cfg
        self.device = device
        self.R = float(cfg.get('patch_radius_m', R_DEFAULT))
        self.centres = self._grid(cfg['length_m'], float(cfg.get('patch_stride_m', GRID_STRIDE)))
        self.k = int(round(np.sqrt(len(self.centres))))
        self.active = np.zeros(len(self.centres), dtype=bool)
        self.blocks = {}
        self.meta = {}
        self.next_id = 0
        self.cost = []

    @staticmethod
    def _grid(L, stride):
        half = (L / 2) * (1 - 1e-9)
        k = int(np.floor(half / stride))
        vals = np.arange(-k, k + 1) * stride
        cx, cy = np.meshgrid(vals, vals, indexing='ij')
        return np.column_stack((cx.ravel(), cy.ravel()))


    def triggered(self, damage, cfg):

        mx = np.zeros(len(self.centres))
        for i, c in enumerate(self.centres):
            nodes, _, _ = patch_nodes(self.points, c, self.R)
            mx[i] = damage[nodes].max() if nodes.size else 0.0
        dmean = float(damage.mean())
        hit = (mx >= float(cfg.get('patch_abs', 0.5))) | (mx >= dmean + float(cfg.get('patch_delta', 0.10)))
        if mx.max() >= 0.6:
            i, j = divmod(int(np.argmax(mx)), self.k)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < self.k and 0 <= jj < self.k:
                        hit[ii * self.k + jj] = True
        return hit & (~self.active), mx


    def _local_problem(self, centre, A, r_p):
        nodes, X, bump = patch_nodes(self.points, centre, self.R)
        if nodes.size < 8:
            return None
        dofs = np.column_stack((2 * nodes, 2 * nodes + 1)).ravel()
        fixed = np.isin(dofs, self.fixed)
        if fixed.all():
            return None
        App = np.asarray(A[dofs][:, dofs].todense(), float)
        rl = np.asarray(r_p[dofs], float).ravel()
        keep = ~fixed
        return dict(nodes=nodes, X=X, bump=bump, dofs=dofs, App=App, r=rl, keep=keep)

    def train(self, centre, A, r_p, time_left=lambda: True, iters=300, lr=3e-3, ridge=1e-10):
        prob = self._local_problem(centre, A, r_p)
        if prob is None:
            return None
        nodes, X, bump = prob['nodes'], prob['X'], prob['bump']
        keep2 = np.repeat(prob['keep'], 1)
        Xt = torch.as_tensor(X, dtype=torch.float64, device=self.device)
        bt = torch.as_tensor(np.repeat(bump, 2), dtype=torch.float64, device=self.device)
        At = torch.as_tensor(prob['App'], dtype=torch.float64, device=self.device)
        rt = torch.as_tensor(prob['r'], dtype=torch.float64, device=self.device)
        mask = torch.as_tensor(np.repeat(prob['keep'], 1), dtype=torch.bool, device=self.device)

        net = PatchNet(int(self.cfg.get('patch_seed', 20261003)) + self.next_id).double().to(self.device)

        def block():
            F = net.features(Xt)
            n = F.shape[0]
            P = torch.zeros((2 * n, NCOL), dtype=torch.float64, device=self.device)
            P[0::2, :WIDTH_OUT] = F
            P[1::2, WIDTH_OUT:] = F
            P = P * bt[:, None]
            return P

        def objective():
            P = block()
            AP = At @ P
            G = 0.5 * (P.t() @ AP + (P.t() @ AP).t())
            tr = torch.trace(G) / G.shape[0]
            G = G + ridge * tr * torch.eye(NCOL, dtype=torch.float64, device=self.device)
            g = P.t() @ rt
            c = torch.linalg.solve(G, g)
            return -0.5 * (g @ c), P.detach(), c.detach()

        with torch.no_grad():
            J0, _, _ = objective()
        best_J = float(J0)
        best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        used = 0
        for it in range(iters):
            if not time_left():
                break
            opt.zero_grad()
            J, _, _ = objective()
            J.backward()
            opt.step()
            used += 1
            if float(J) < best_J:
                best_J = float(J)
                best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best)
        with torch.no_grad():
            _, P_best, _ = objective()
        P_np = P_best.cpu().numpy()

        rows = np.empty(2 * nodes.size, dtype=int)
        rows[0::2] = 2 * nodes
        rows[1::2] = 2 * nodes + 1
        vals = P_np.copy()
        zero = ~prob['keep']
        if zero.any():
            vals[np.repeat(zero, 2)[:vals.shape[0]]] = 0.0

        pid = self.next_id
        gain0 = max(0.0, -float(J0))
        gainb = max(0.0, -best_J)
        self.blocks[pid] = (rows, vals)
        self.meta[pid] = dict(
            patch_id=pid, centre=[float(centre[0]), float(centre[1])], R=self.R,
            source_seed=int(self.cfg.get('patch_seed', 20261003)) + pid,
            J_initial=float(J0), J_best=best_J,
            gain_abs=float(gainb - gain0), gain_rel=float((gainb - gain0) / max(gain0, 1e-30)),
            n_nodes=int(nodes.size), n_columns=NCOL, iterations=int(used),
            hidden_parameters_sha=hashlib.sha256(
                b''.join(v.cpu().numpy().tobytes() for v in best.values())).hexdigest(),
            feature_columns_sha=hashlib.sha256(np.ascontiguousarray(vals).tobytes()).hexdigest())
        self.next_id += 1
        self.active[self._nearest(centre)] = True
        return self.meta[pid]

    def _nearest(self, centre):
        d = np.hypot(self.centres[:, 0] - centre[0], self.centres[:, 1] - centre[1])
        return int(np.argmin(d))


    def sparse_block(self):

        ids = sorted(self.blocks)
        if not ids:
            return None
        n = 2 * len(self.points)
        rr, cc, vv = [], [], []
        for j, pid in enumerate(ids):
            rows, vals = self.blocks[pid]
            rr.append(np.repeat(rows, NCOL))
            cc.append(np.tile(np.arange(NCOL), rows.size) + j * NCOL)
            vv.append(vals.ravel())
        return sp.csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                             shape=(n, NCOL * len(ids)))


    def payload(self):
        d = dict(active=self.active, ids=np.array(sorted(self.blocks), dtype=int),
                 meta=json.dumps(self.meta))
        for pid,(rows,vals) in self.blocks.items():
            d['rows_%d' % pid] = rows
            d['vals_%d' % pid] = vals
        return d

    def n_columns(self):
        return NCOL * len(self.blocks)


    def state(self):
        return dict(n_columns=self.n_columns(), meta=self.meta,
                    blocks={str(k): (v[0], v[1]) for k, v in self.blocks.items()},
                    active=self.active)

    def save(self, path):
        st = self.state()
        np.savez_compressed(path,
                            active=self.active,
                            ids=np.array(sorted(self.blocks), dtype=int),
                            meta=json.dumps(st['meta']),
                            **{f'rows_{k}': v[0] for k, v in st['blocks'].items()},
                            **{f'vals_{k}': v[1] for k, v in st['blocks'].items()})

    def load(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.active = z['active'].copy()
            self.meta = json.loads(str(z['meta']))
            self.blocks = {}
            for pid in z['ids']:
                self.blocks[int(pid)] = (z[f'rows_{pid}'].copy(), z[f'vals_{pid}'].copy())
            self.next_id = int(max(self.blocks)) + 1 if self.blocks else 0
