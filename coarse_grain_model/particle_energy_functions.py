import numpy as np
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

    def wca(self, r, s):
        """Repulsion (WCA): shifted to 0 at contact distance s, zero beyond it."""
        x = (s / r)**6
        return np.where(r < s, x * x - 2 * x + 1, 0.0)

    def att(self, r, s, rc):
        """Attraction with unit depth: -1 inside s, cos^2 decay to 0 at the cutoff rc."""
        return np.where(r < s, -1.0,
               np.where(r < rc, -np.cos(np.pi * (r - s) / (2 * (rc - s)))**2, 0.0))

    def pair_energy(self, r, is_head, eps):
        """Energy of the solute with lipid beads at distances r.
        is_head: True for head beads (repulsion only), False for tail beads"""
        rep_head = self.wca(r, self.rmin_hs)
        rep_tail = self.wca(r, self.rmin_st)
        attr_tail = self.att(r, self.rmin_st, self.rc_s)
        return np.where(is_head, rep_head, rep_tail + eps * attr_tail)
    
    def total_energy(self, solute_pos, frame, eps):
            """Total energy of a solute at some solute_pos with every lipid
            bead in a frozen membrane frame. Periodic box, minimum image."""
            box = frame["box"]
            d = frame["pos"] - solute_pos
            d -= box * np.round(d / box) # minimum-image displacement
            r = np.linalg.norm(d, axis=1)
            near = r < self.rc_s  # beads beyond the cutoff contribute 0
            is_head = frame["type"][near] == 1
            return self.pair_energy(r[near], is_head, eps).sum()
    
