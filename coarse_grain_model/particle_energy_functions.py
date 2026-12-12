import numpy as np
from scipy.spatial import KDTree

class ParticleEnergyFunctions: 

    def __init__(self, b_s=0.7, head_factor=0.95, wc_s=1.0, kT=1.1):
        self.kT = kT
        self.b_s = b_s # solute size param
        self.rmin_st = 2**(1/6) * b_s # solute–tail contact distance
        self.rmin_hs = 2**(1/6) * b_s * head_factor # solute–head contact distance (heads slightly smaller)
        self.wc_s = wc_s # range of the tail attraction
        self.rc_s = self.rmin_st + self.wc_s # cutoff

    def read_mem_data(self, filename):
        frames = []
        with open(filename) as f:
            while True:
                line = f.readline()
                if not line:
                    break
                if line.startswith("ITEM: TIMESTEP"):
                    step = int(f.readline()); f.readline()
                    n = int(f.readline()); f.readline()
                    bounds = np.array([f.readline().split()[:2] for _ in range(3)], float)
                    cols = f.readline().split()[2:]              # ['id','mol','type','x','y','z']
                    data = np.loadtxt([f.readline() for _ in range(n)])
                    frames.append(dict(step=step, lo=bounds[:, 0], box=bounds[:, 1] - bounds[:, 0],
                                    type=data[:, cols.index("type")].astype(int),
                                    pos=data[:, [cols.index(c) for c in ("x", "y", "z")]]))
        return frames

    def bilary_center_z(self, z):
        """The bilayer center is the averag z of all lipid beads"""
        return z.mean()

    def wca(self, r, s):
        """Repulsion (WCA): shifted to 0 at contact distance s, zero beyond it."""
        x = (s / r)**6
        return np.where(r < s, x * x - 2 * x + 1, 0.0)

    def att(self, r, s, rc):
        """Attraction with unit depth: -1 inside s, cos^2 decay to 0 at the cutoff rc."""
        return np.where(r < s, -1.0,
               np.where(r < rc, -np.cos(np.pi * (r - s) / (2 * (rc - s)))**2, 0.0))

    def pair_energy(self, r, is_head, eps_s):
        """Energy of the solute with lipid beads at distances r.
        is_head: True for head beads (repulsion only), False for tail beads
        (repulsion + eps_s * attraction)."""
        rep_head = self.wca(r, self.rmin_hs)
        rep_tail = self.wca(r, self.rmin_st)
        attr_tail = self.att(r, self.rmin_st, self.rc_s)
        return np.where(is_head, rep_head, rep_tail + eps_s * attr_tail)

    # ---------------- Widom insertion ----------------

    def insert_frame(self, frame, n_ins, rng):
        """Insert n_ins ghost solutes at random positions in one snapshot.

        Returns, for every test point:
          z_rel : height relative to the bilayer center
          U_rep : total repulsion with nearby lipid beads  (energy at eps_s = 0)
          A     : total unit tail attraction               (so dU = U_rep + eps_s * A)
        """
        box = frame["box"]
        pos = (frame["pos"] - frame["lo"]) % box        # wrap beads into [0, box)
        typ = frame["type"]
        zc = self.bilary_center_z(pos[:, 2])

        ins = rng.random((n_ins, 3)) * box              # random test positions

        # every (test point i, lipid bead j) pair closer than the cutoff, periodic box
        pairs = KDTree(ins, boxsize=box).sparse_distance_matrix(
            KDTree(pos, boxsize=box), self.rc_s, output_type="ndarray")
        i, j, r = pairs["i"], pairs["j"], pairs["v"]
        is_head = typ[j] == 1

        # split the energy into repulsion and attraction (both from pair_energy)
        u0 = self.pair_energy(r, is_head, 0.0)          # repulsion only
        u1 = self.pair_energy(r, is_head, 1.0)          # repulsion + unit attraction
        U_rep = np.bincount(i, weights=u0, minlength=n_ins)
        A = np.bincount(i, weights=u1 - u0, minlength=n_ins)

        z_rel = (ins[:, 2] - zc + box[2] / 2) % box[2] - box[2] / 2
        return z_rel, U_rep, A

    def widom_profile(self, frames, eps_list, n_ins=20000, dz=0.25, z_max=8.0,
                      n_blocks=4, seed=0):
        """Free-energy profile G(|z|) from Widom insertion over all frames.

        G(z) = -kT ln < exp(-dU/kT) >  over test points at height |z|

        Returns a dict:
          z      : bin centers, distance from the bilayer center (sigma)
          G      : G/kT, shape (len(eps_list), n_bins); inf where nothing fit
          G_err  : standard error of G/kT from n_blocks blocks of frames
          n_fit  : per bin, number of test points with repulsion < 3 kT
          n_ins  : per bin, total number of test points
          eps    : the eps_s values
        """
        eps_list = np.asarray(eps_list, float)
        rng = np.random.default_rng(seed)
        edges = np.arange(0.0, z_max + 1e-9, dz)
        nb = len(edges) - 1
        S = np.zeros((len(frames), len(eps_list), nb))  # sum of exp(-dU/kT), per frame
        N = np.zeros((len(frames), nb))                 # test points per frame and bin
        n_fit = np.zeros(nb)

        for f, frame in enumerate(frames):
            z_rel, U_rep, A = self.insert_frame(frame, n_ins, rng)
            k = np.digitize(np.abs(z_rel), edges) - 1   # bin index of |z_rel|
            ok = (k >= 0) & (k < nb)
            N[f] = np.bincount(k[ok], minlength=nb)
            n_fit += np.bincount(k[ok], weights=(U_rep[ok] < 3 * self.kT), minlength=nb)
            for e, eps_s in enumerate(eps_list):
                w = np.exp(-(U_rep + eps_s * A) / self.kT)
                S[f, e] = np.bincount(k[ok], weights=w[ok], minlength=nb)

        def G_from(Ssum, Nsum):
            with np.errstate(divide="ignore", invalid="ignore"):
                return -np.log(Ssum / Nsum)

        G = G_from(S.sum(0), N.sum(0))
        blocks = np.array_split(np.arange(len(frames)), n_blocks)
        G_blocks = np.array([G_from(S[b].sum(0), N[b].sum(0)) for b in blocks])
        with np.errstate(invalid="ignore"):
            G_err = G_blocks.std(0, ddof=1) / np.sqrt(n_blocks)

        return dict(z=0.5 * (edges[1:] + edges[:-1]), G=G, G_err=G_err,
                    n_fit=n_fit, n_ins=N.sum(0), eps=eps_list)


