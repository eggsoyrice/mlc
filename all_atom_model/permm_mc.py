"""PerMM flexible MC engine, extracted from PerMM_05_optimized_resumable.
Neutral-state physics; GBSA hydration is approximate. No simulation on import.
Use run_simulations(settings) from Jupyter or a Python script.
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from pathlib import Path
from dataclasses import dataclass, asdict
from functools import lru_cache
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from rdkit.Chem import rdMolTransforms
from time import perf_counter
import importlib.metadata
import warnings, json, copy, hashlib, os, time, io
from scipy.signal import correlate
from scipy.stats import pearsonr, spearmanr
from tqdm.auto import tqdm
import rdkit


# Curated small-molecule panel. All SMILES represent neutral forms.
# Ionization labels are qualitative, not pKa estimates.
FUNCTIONAL_GROUPS = {'Hydrocarbons': [('Butane', 'CCCC', 'neutral'),
                  ('Pentane', 'CCCCC', 'neutral'),
                  ('Hexane', 'CCCCCC', 'neutral'),
                  ('Heptane', 'CCCCCCC', 'neutral'),
                  ('Octane', 'CCCCCCCC', 'neutral'),
                  ('Cyclohexane', 'C1CCCCC1', 'neutral')],
 'Alcohols': [('Methanol', 'CO', 'neutral'),
              ('Ethanol', 'CCO', 'neutral'),
              ('1-Propanol', 'CCCO', 'neutral'),
              ('2-Propanol', 'CC(O)C', 'neutral'),
              ('1-Butanol', 'CCCCO', 'neutral'),
              ('1-Pentanol', 'CCCCCO', 'neutral'),
              ('1-Hexanol', 'CCCCCCO', 'neutral'),
              ('Octanol', 'CCCCCCCCO', 'neutral')],
 'Polyols': [('Ethylene glycol', 'OCCO', 'neutral'),
             ('Propylene glycol', 'CC(O)CO', 'neutral'),
             ('1,3-Propanediol', 'OCCCO', 'neutral'),
             ('1,4-Butanediol', 'OCCCCO', 'neutral'),
             ('Glycerol', 'OCC(O)CO', 'neutral')],
 'Aromatic substitutions': [('Benzene', 'c1ccccc1', 'neutral'),
                            ('Toluene', 'Cc1ccccc1', 'neutral'),
                            ('Ethylbenzene', 'CCc1ccccc1', 'neutral'),
                            ('Phenol', 'Oc1ccccc1', 'acid'),
                            ('Anisole', 'COc1ccccc1', 'neutral'),
                            ('Aniline', 'Nc1ccccc1', 'base'),
                            ('Benzyl alcohol', 'OCc1ccccc1', 'neutral'),
                            ('Catechol', 'Oc1ccccc1O', 'ambiguous')],
 'Ethers': [('Dimethyl ether', 'COC', 'neutral'),
            ('Diethyl ether', 'CCOCC', 'neutral'),
            ('Tetrahydrofuran', 'C1CCOC1', 'neutral'),
            ('1,4-Dioxane', 'O1CCOCC1', 'neutral')],
 'Carbonyls': [('Acetaldehyde', 'CC=O', 'neutral'),
               ('Acetone', 'CC(=O)C', 'neutral'),
               ('2-Butanone', 'CCC(=O)C', 'neutral'),
               ('Cyclohexanone', 'O=C1CCCCC1', 'neutral'),
               ('Benzaldehyde', 'O=Cc1ccccc1', 'neutral')],
 'Esters': [('Methyl acetate', 'CC(=O)OC', 'neutral'),
            ('Ethyl acetate', 'CC(=O)OCC', 'neutral'),
            ('Methyl propionate', 'CCC(=O)OC', 'neutral'),
            ('Methyl benzoate', 'COC(=O)c1ccccc1', 'neutral')],
 'Amides': [('Acetamide', 'CC(=O)N', 'neutral'),
            ('N-Methylacetamide', 'CC(=O)NC', 'neutral'),
            ('N,N-Dimethylacetamide', 'CC(=O)N(C)C', 'neutral'),
            ('N,N-Dimethylformamide', 'CN(C)C=O', 'neutral'),
            ('Benzamide', 'NC(=O)c1ccccc1', 'neutral'),
            ('2-Pyrrolidone', 'O=C1CCCN1', 'neutral')],
 'Nitriles': [('Acetonitrile', 'CC#N', 'neutral'),
              ('Propionitrile', 'CCC#N', 'neutral'),
              ('Benzonitrile', 'N#Cc1ccccc1', 'neutral')],
 'Carboxylic acids': [('Acetic acid', 'CC(=O)O', 'acid'),
                      ('Propionic acid', 'CCC(=O)O', 'acid'),
                      ('Butyric acid', 'CCCC(=O)O', 'acid'),
                      ('Benzoic acid', 'O=C(O)c1ccccc1', 'acid')],
 'Amines': [('Ethylamine', 'CCN', 'base'),
            ('Diethylamine', 'CCNCC', 'base'),
            ('Triethylamine', 'CCN(CC)CC', 'base'),
            ('Pyridine', 'n1ccccc1', 'base'),
            ('Piperidine', 'N1CCCCC1', 'base')],
 'Sulfur compounds': [('Ethanethiol', 'CCS', 'acid'),
                      ('Dimethyl sulfide', 'CSC', 'neutral'),
                      ('Dimethyl sulfoxide', 'CS(C)=O', 'neutral'),
                      ('Sulfolane', 'O=S1(=O)CCCC1', 'neutral')],
 'Halogen substitutions': [('Fluorobenzene', 'Fc1ccccc1', 'neutral'),
                           ('Chlorobenzene', 'Clc1ccccc1', 'neutral'),
                           ('Bromobenzene', 'Brc1ccccc1', 'neutral')],
 'Heteroaromatics': [('Furan', 'o1cccc1', 'neutral'),
                     ('Thiophene', 's1cccc1', 'neutral'),
                     ('Pyrrole', '[nH]1cccc1', 'neutral'),
                     ('Indole', 'c1ccc2[nH]ccc2c1', 'neutral')],
 'Intramolecular H-bond probes': [('2-Hydroxybenzaldehyde', 'O=Cc1ccccc1O', 'acid'),
                                  ('3-Hydroxybenzaldehyde', 'O=Cc1cccc(O)c1', 'acid'),
                                  ('4-Hydroxybenzaldehyde', 'O=Cc1ccc(O)cc1', 'acid'),
                                  ('Methyl salicylate', 'COC(=O)c1ccccc1O', 'acid'),
                                  ('Methyl 4-hydroxybenzoate', 'COC(=O)c1ccc(O)cc1', 'acid')]}
PILOT_NAMES = ['Benzene', 'Hexane', 'Cyclohexane', 'Ethanol', '1-Butanol', 'Ethylene glycol', 'Propylene glycol', '1,4-Butanediol', 'Glycerol', 'Phenol', 'Anisole', 'Diethyl ether', 'Acetone', 'Ethyl acetate', 'Acetamide', 'N,N-Dimethylacetamide', 'Acetonitrile', 'Acetic acid', 'Ethylamine', 'Pyridine', 'Dimethyl sulfoxide', 'Chlorobenzene', '2-Hydroxybenzaldehyde', '4-Hydroxybenzaldehyde']

def library_table():
    rows=[]
    for family, entries in FUNCTIONAL_GROUPS.items():
        for name, smiles, ionization in entries:
            mol=Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError(f'Invalid library SMILES: {name}')
            rows.append(dict(family=family,ligand=name,SMILES=smiles,ionization=ionization,
                             MW=Descriptors.MolWt(mol),RotB=rdMolDescriptors.CalcNumRotatableBonds(mol),
                             TPSA=rdMolDescriptors.CalcTPSA(mol),HBD=rdMolDescriptors.CalcNumHBD(mol),HBA=rdMolDescriptors.CalcNumHBA(mol)))
    return pd.DataFrame(rows)

def default_settings():
    """Return independent run settings; edit in the notebook."""
    return dict(
        PRESET='custom',
        SYMMETRY_MODE='half',  # half: negative centers; pooled: all centers, symmetric WHAM; full: unconstrained
        LIGAND_SOURCE='functional',
        DEMO_NAMES=['Benzene', 'Glycerol', 'Ibuprofen'],
        BENCHMARK_NAMES=None,
        MAX_LIGANDS=None,
        MAX_MW=None,
        INCLUDE_IONIZABLE_NEUTRAL_FORMS=False,
        ALLOWED_LIPIDS=None,
        BLM_ID=1,
        DATA_DIR=Path.cwd(),
        SMILES_OVERRIDES={},
        RUN_BASELINE=True,
        RUN_MATCHED_BASELINE=False,
        RUN_ANNEAL=False,
        RUN_UMBRELLA=True,
        RUN_FLEXIBLE=True,
        RIGID_CONTROL=False,
        AUTO_RIGID_NO_TORSIONS=False,
        HYDRATION='obc2',
        ASA_METHOD='fast',
        RUN_VALIDATION=True,
        SHOW_PROGRESS=True,
        MAX_RUNTIME_HOURS=4.0,
        MAX_NEW_CHAINS=None,
        RESUME=True,
        SAVE_CHECKPOINTS=True,
        CHECKPOINT_ROOT=Path('permm_checkpoints_v5'),
        SAVE_RESULTS=True,
        OUTPUT_ROOT=Path('permm_results_v5'),
        SAVE_TRAJECTORY=False,
        TARGET_PH=[5.0, 6.5, 7.4],
        PKA_OVERRIDES={},
        USE_DATABASE_SINGLE_PKA=False,
        FUNCTIONAL_NAMES=None,
        FUNCTIONAL_FAMILIES=None,
        INCLUDE_FUNCTIONAL_IONIZABLE=True,
        CUSTOM_STEPS=5000,
        CUSTOM_BURN=1000,
        CUSTOM_THIN=5,
        CUSTOM_ASA_POINTS=512,
        CUSTOM_WINDOW_SPACING=5.,
        CUSTOM_K_UMB=.15,
        CUSTOM_REPLICAS=2,
        CUSTOM_ANNEAL_STEPS=1000,
        CUSTOM_ANNEAL_SPACING=5.,
        CUSTOM_ANNEAL_RESTARTS=2,
        SEED=2026,
        seed=42,
        n_confs=8,
        T=298.0,
        DMEMBR=30.0,
        MOLECULES_CSV=None,
        EXPERIMENTAL_CSV=None,
    )

def inefficiency(x):
    x=np.asarray(x,float); x=x-x.mean(); n=len(x)
    if n<4 or np.dot(x,x)<1e-12: return float(max(1,n))
    ac=correlate(x,x,mode='full',method='fft')[n-1:]/np.dot(x,x)
    positive=ac[1:]; stop=np.flatnonzero(positive<=0); end=stop[0] if len(stop) else min(len(positive),n//2)
    return float(np.clip(1+2*positive[:end].sum(),1,n))

def reconstruct_wham(series,centers,k,edges=None,rt=.001987204*298.,max_iter=30000,tol=1e-8,folded=False):
    """WHAM with optional exact symmetry constraint, retaining real chain counts.

    Signed harmonic umbrellas remain unchanged. For u=abs(z), marginalize
    their Boltzmann factors over both signs. Reflect the estimated PMF, not samples.
    """
    if edges is None: edges=np.arange(-50.,50.0001,.5)
    centers=np.asarray(centers,float); edges=np.asarray(edges,float)
    if folded:
        if not np.allclose(edges,-edges[::-1]) or not np.any(edges==0): raise ValueError('Folded WHAM needs symmetric edges with zero boundary')
        edges=edges[edges>=0]
    z=(edges[:-1]+edges[1:])/2
    if len(series)!=len(centers) or any(len(x)<2 for x in series): raise ValueError('Each series must have >=2 samples')
    values=[np.abs(x) for x in series] if folded else series
    raw=np.array([np.histogram(x,bins=edges)[0] for x in values],float)
    if np.any(raw.sum(axis=1)!=np.array([len(x) for x in series])): raise ValueError('Samples outside histogram grid')
    g=np.array([max(inefficiency(x),inefficiency(v)) for x,v in zip(series,values)]); H=raw/g[:,None]; N=H.sum(axis=1)
    occupied=H.sum(axis=0)>0; zz=z[occupied]; H=H[:,occupied]
    if not occupied.any(): raise ValueError('No occupied bins')
    W=.5*k*(zz[None,:]-centers[:,None])**2/rt
    if folded:
        Wneg=.5*k*(-zz[None,:]-centers[:,None])**2/rt
        W=-np.logaddexp(-W,-Wneg)+np.log(2.)
    f=np.zeros(len(centers)); lognum=np.log(H.sum(axis=0)); converged=False
    for it in range(max_iter):
        lp=lognum-logsumexp(np.log(N)[:,None]+f[:,None]-W,axis=0); lp-=logsumexp(lp)
        fn=-logsumexp(lp[None,:]-W,axis=1); fn-=fn[0]
        if np.max(abs(fn-f))<tol: f=fn; converged=True; break
        f=fn
    lp=lognum-logsumexp(np.log(N)[:,None]+f[:,None]-W,axis=0); lp-=logsumexp(lp)
    G=np.full(len(z),np.nan); G[occupied]=-rt*lp
    left=(z<=-32)&(z>=-38)&occupied; right=(z>=32)&(z<=38)&occupied
    if not right.any() or (not folded and not left.any()): raise ValueError('Bulk reference needs sampled bins')
    bulk=right if folded else left|right; G-=G[bulk].mean()
    # In folded space, pool opposing centers for overlap only (not sample counts).
    group_centers=np.abs(centers) if folded else centers
    unique=np.unique(group_centers); pooled=np.stack([raw[group_centers==c].sum(axis=0) for c in unique]); normalized=pooled/pooled.sum(axis=1,keepdims=True)
    overlap=np.minimum(normalized[:-1],normalized[1:]).sum(axis=1)
    water_delta=np.nan if folded else float(G[right].mean()-G[left].mean())
    symmetry_rmse=np.nan if folded else float(np.sqrt(np.nanmean((G-G[::-1])**2)))
    if folded:
        z=np.r_[-z[::-1],z]; G=np.r_[G[::-1],G]; occupied=np.r_[occupied[::-1],occupied]
    return dict(z=z,G=G,occupied=occupied,raw=raw,centers=centers,window_centers=unique,overlap=overlap,inefficiency=g,effective_samples=N,converged=converged,iterations=it+1,water_delta=water_delta,symmetry_rmse=symmetry_rmse,folded=folded)


def run_simulations(settings=None, *, report=None):
    """Run selected molecules; return tables and output directory. No plotting.

    Uses v5.2 checkpoint keys for unchanged physical settings. The runtime budget
    covers baseline and MC, not preparation/validation/analysis. Completed chains
    are durable; interrupted chains restart. report can be IPython.display.display.
    """
    opts=default_settings()
    if settings is not None:
        unknown=set(settings)-set(opts)
        if unknown: raise ValueError(f'Unknown settings: {unknown}')
        opts.update(settings)
    def display(obj):
        if report is not None: report(obj)
    PRESET=opts['PRESET']
    SYMMETRY_MODE=opts['SYMMETRY_MODE']
    if SYMMETRY_MODE not in ('half','pooled','full'): raise ValueError('Unknown SYMMETRY_MODE')
    folded=SYMMETRY_MODE!='full'
    LIGAND_SOURCE=opts['LIGAND_SOURCE']
    DEMO_NAMES=opts['DEMO_NAMES']
    BENCHMARK_NAMES=opts['BENCHMARK_NAMES']
    MAX_LIGANDS=opts['MAX_LIGANDS']
    MAX_MW=opts['MAX_MW']
    INCLUDE_IONIZABLE_NEUTRAL_FORMS=opts['INCLUDE_IONIZABLE_NEUTRAL_FORMS']
    ALLOWED_LIPIDS=opts['ALLOWED_LIPIDS']
    BLM_ID=opts['BLM_ID']
    DATA_DIR=opts['DATA_DIR']
    SMILES_OVERRIDES=opts['SMILES_OVERRIDES']
    RUN_BASELINE=opts['RUN_BASELINE']
    RUN_MATCHED_BASELINE=opts['RUN_MATCHED_BASELINE']
    RUN_ANNEAL=opts['RUN_ANNEAL']
    RUN_UMBRELLA=opts['RUN_UMBRELLA']
    RUN_FLEXIBLE=opts['RUN_FLEXIBLE']
    RIGID_CONTROL=opts['RIGID_CONTROL']
    AUTO_RIGID_NO_TORSIONS=opts['AUTO_RIGID_NO_TORSIONS']
    HYDRATION=opts['HYDRATION']
    ASA_METHOD=opts['ASA_METHOD']
    RUN_VALIDATION=opts['RUN_VALIDATION']
    SHOW_PROGRESS=opts['SHOW_PROGRESS']
    MAX_RUNTIME_HOURS=opts['MAX_RUNTIME_HOURS']
    MAX_NEW_CHAINS=opts['MAX_NEW_CHAINS']
    RESUME=opts['RESUME']
    SAVE_CHECKPOINTS=opts['SAVE_CHECKPOINTS']
    CHECKPOINT_ROOT=opts['CHECKPOINT_ROOT']
    SAVE_RESULTS=opts['SAVE_RESULTS']
    OUTPUT_ROOT=opts['OUTPUT_ROOT']
    SAVE_TRAJECTORY=opts['SAVE_TRAJECTORY']
    TARGET_PH=opts['TARGET_PH']
    PKA_OVERRIDES=opts['PKA_OVERRIDES']
    USE_DATABASE_SINGLE_PKA=opts['USE_DATABASE_SINGLE_PKA']
    FUNCTIONAL_NAMES=opts['FUNCTIONAL_NAMES']
    FUNCTIONAL_FAMILIES=opts['FUNCTIONAL_FAMILIES']
    INCLUDE_FUNCTIONAL_IONIZABLE=opts['INCLUDE_FUNCTIONAL_IONIZABLE']
    CUSTOM_STEPS=opts['CUSTOM_STEPS']
    CUSTOM_BURN=opts['CUSTOM_BURN']
    CUSTOM_THIN=opts['CUSTOM_THIN']
    CUSTOM_ASA_POINTS=opts['CUSTOM_ASA_POINTS']
    CUSTOM_WINDOW_SPACING=opts['CUSTOM_WINDOW_SPACING']
    CUSTOM_K_UMB=opts['CUSTOM_K_UMB']
    CUSTOM_REPLICAS=opts['CUSTOM_REPLICAS']
    CUSTOM_ANNEAL_STEPS=opts['CUSTOM_ANNEAL_STEPS']
    CUSTOM_ANNEAL_SPACING=opts['CUSTOM_ANNEAL_SPACING']
    CUSTOM_ANNEAL_RESTARTS=opts['CUSTOM_ANNEAL_RESTARTS']
    SEED=opts['SEED']
    seed=opts['seed']
    n_confs=opts['n_confs']
    T=opts['T']
    DMEMBR=opts['DMEMBR']
    MOLECULES_CSV=opts['MOLECULES_CSV']
    EXPERIMENTAL_CSV=opts['EXPERIMENTAL_CSV']
    DATA_DIR=Path(DATA_DIR); CHECKPOINT_ROOT=Path(CHECKPOINT_ROOT); OUTPUT_ROOT=Path(OUTPUT_ROOT)
    MOLECULES_CSV=Path(MOLECULES_CSV) if MOLECULES_CSV is not None else DATA_DIR/'molecules-2026-12-13.csv'
    EXPERIMENTAL_CSV=Path(EXPERIMENTAL_CSV) if EXPERIMENTAL_CSV is not None else DATA_DIR/'experimental_measurements-2026-12-13.csv'
    import pypermm
    from pypermm.atoms import Atom, assign_atom_types, assign_ionization
    from pypermm.dipoles import assign_dipoles, assign_hbonds, read_dipole_lib_json
    from pypermm.asa import calculate_asa
    from pypermm.membrane import build_membrane_profile
    from pypermm.orientation import prepare_atom_arrays, find_best_orientation_batch, ROT_Z
    from pypermm.pypermm import run_permm
    from pypermm.permeability import calculate_permeability
    VERSION = importlib.metadata.version('pypermm')
    if VERSION != '0.0.4': warnings.warn(f'Expected pypermm 0.0.4; found {VERSION}. Check parity below.')

    RT = .001987204*T
    box = np.array([100.,100.,100.]); box_lo,box_hi=-box/2,box/2
    initial_depth = 35.
    if PRESET == 'pilot':
        WINDOW_SPACING=5.; K_UMB=.15; N_REPLICAS=2
        N_MC_STEPS=1200; N_BURN_IN=300; THIN=5; ASA_POINTS=512
        ANNEAL_SPACING=5.; ANNEAL_STEPS=300; ANNEAL_RESTARTS=2
    elif PRESET == 'production':
        WINDOW_SPACING=2.5; K_UMB=.4; N_REPLICAS=3
        N_MC_STEPS=20000; N_BURN_IN=5000; THIN=10; ASA_POINTS=2048
        ANNEAL_SPACING=2.5; ANNEAL_STEPS=5000; ANNEAL_RESTARTS=4
    elif PRESET == 'custom':
        WINDOW_SPACING=CUSTOM_WINDOW_SPACING; K_UMB=CUSTOM_K_UMB; N_REPLICAS=CUSTOM_REPLICAS
        N_MC_STEPS=CUSTOM_STEPS; N_BURN_IN=CUSTOM_BURN; THIN=CUSTOM_THIN; ASA_POINTS=CUSTOM_ASA_POINTS
        ANNEAL_SPACING=CUSTOM_ANNEAL_SPACING; ANNEAL_STEPS=CUSTOM_ANNEAL_STEPS; ANNEAL_RESTARTS=CUSTOM_ANNEAL_RESTARTS
    else: raise ValueError('Unknown PRESET')
    CENTERS=np.arange(-35.,35.+1e-8,WINDOW_SPACING) if PRESET!='production' else np.arange(-37.5,37.5+1e-8,WINDOW_SPACING)
    ANNEAL_DEPTHS=np.arange(-35.,35.+1e-8,ANNEAL_SPACING)
    assert np.allclose(CENTERS, -CENTERS[::-1]), "Window spacing must divide the full depth range symmetrically."
    assert np.allclose(ANNEAL_DEPTHS, -ANNEAL_DEPTHS[::-1]), "Annealing spacing must be symmetric."
    assert N_MC_STEPS>N_BURN_IN>=0 and THIN>0 and N_REPLICAS>=1 and ASA_POINTS>0
    assert N_MC_STEPS//THIN-N_BURN_IN//THIN>=4 and K_UMB>0 and len(CENTERS)>1
    assert CENTERS[0]<=-32 and CENTERS[-1]>=32
    assert MAX_LIGANDS is None or MAX_LIGANDS>0
    assert MAX_RUNTIME_HOURS is None or MAX_RUNTIME_HOURS>0
    assert MAX_NEW_CHAINS is None or MAX_NEW_CHAINS>=0
    assert HYDRATION in ('none','obc2') and ASA_METHOD in ('fast','package')
    if SYMMETRY_MODE=='half':
        if not np.any(np.isclose(CENTERS,0.,atol=1e-8)) or not np.any(np.isclose(ANNEAL_DEPTHS,0.,atol=1e-8)):
            raise ValueError('Half mode needs a center at z=0; choose a spacing that divides the half range.')
        CENTERS=CENTERS[CENTERS<=1e-8]; CENTERS[np.isclose(CENTERS,0.)]=0.
        ANNEAL_DEPTHS=ANNEAL_DEPTHS[ANNEAL_DEPTHS<=1e-8]; ANNEAL_DEPTHS[np.isclose(ANNEAL_DEPTHS,0.)]=0.
    profile=build_membrane_profile(dmembr=DMEMBR)
    if folded:
        grid=np.asarray(profile.z,float)
        common=(grid>=-grid[-1])&(grid<=-grid[0])
        for key in ('sig','edip','ehbond','eclm'):
            a=np.atleast_2d(np.asarray(getattr(profile,key),float))
            for row in a:
                if not np.allclose(row[common],np.interp(-grid[common],grid,row),atol=1e-6,rtol=1e-5):
                    raise ValueError(f'Membrane profile {key} is not symmetric; use SYMMETRY_MODE=full.')
    print('Symmetry mode:',SYMMETRY_MODE)
    DIPOLE_TABLE=read_dipole_lib_json(Path(pypermm.__file__).parent/'dipole_lib.json')
    print(f'PyPermm {VERSION} | {PRESET} | {len(CENTERS)} windows x {N_REPLICAS} replicas | {N_MC_STEPS:,} steps/chain')


    # Results for independent plotting, including histograms from completed chains only.
    catalog_df=library_table().set_index('ligand')
    catalog_kind=catalog_df.ionization.to_dict()


    def normalize_name(name):
        name=str(name).strip().casefold()
        return {'n-hexane':'hexane','1-octanol':'octanol','n-octanol':'octanol',
                'glycerin':'glycerol','glycerine':'glycerol','n-butanol':'1-butanol','butanol':'1-butanol','n-propanol':'1-propanol','isopropanol':'2-propanol','isopropyl alcohol':'2-propanol','n-pentanol':'1-pentanol','n-hexanol':'1-hexanol','2-propanone':'acetone'}.get(name,name)

    molecules=pd.DataFrame(); exp_blm=pd.DataFrame(); benchmark_df=pd.DataFrame()
    if MOLECULES_CSV.exists():
        molecules=pd.read_csv(MOLECULES_CSV); molecules.columns=molecules.columns.str.strip()
        for col in ['id','pubchem','molecular_weight','logp0_blm']:
            molecules[col]=pd.to_numeric(molecules[col],errors='coerce')
        molecules['match_name']=molecules['name'].map(normalize_name)
    if len(molecules) and EXPERIMENTAL_CSV.exists():
        experimental=pd.read_csv(EXPERIMENTAL_CSV); experimental.columns=experimental.columns.str.strip()
        for col in ['molecule_id','membrane_system_id','log_perm_coeff']:
            experimental[col]=pd.to_numeric(experimental[col],errors='coerce')
        print('Measurements by membrane system:',experimental.groupby('membrane_system_id').size().to_dict())
        states=experimental.charged_state.fillna('').str.strip().str.lower()
        exp_blm=experimental.loc[(experimental.membrane_system_id==BLM_ID) &
            states.isin(['neutral','unionized','un-ionized','nonionized','non-ionized','uncharged']) &
            np.isfinite(experimental.log_perm_coeff)].copy()
        info=molecules[['id','name','pubchem','group_name_cache','molecular_weight','pKa','logp0_blm']].rename(columns={'id':'molecule_id','name':'ligand','group_name_cache':'group','molecular_weight':'MW','logp0_blm':'PerMM_logP'})
        exp_blm=exp_blm.merge(info,on='molecule_id',validate='many_to_one')
        if not INCLUDE_IONIZABLE_NEUTRAL_FORMS:
            exp_blm=exp_blm.loc[exp_blm.group.str.strip().str.lower().eq('neutral')]
        if ALLOWED_LIPIDS is not None: exp_blm=exp_blm.loc[exp_blm.lipid_composition.isin(ALLOWED_LIPIDS)]
        benchmark_df=exp_blm.groupby('molecule_id').agg(ligand=('ligand','first'),pubchem=('pubchem','first'),group=('group','first'),MW=('MW','first'),pKa=('pKa','first'),Experimental_logP=('log_perm_coeff','mean'),Experimental_SD=('log_perm_coeff','std'),n_measurements=('log_perm_coeff','count'),PerMM_logP=('PerMM_logP','first'),lipid_compositions=('lipid_composition',lambda x:'; '.join(sorted(set(x.dropna().astype(str)))))).reset_index()
        benchmark_df['match_name']=benchmark_df.ligand.map(normalize_name)
        print('Eligible neutral BLM compounds:',len(benchmark_df),'measurements:',len(exp_blm))
        display(benchmark_df.head(10))
    elif LIGAND_SOURCE=='benchmark':
        raise FileNotFoundError('Benchmark mode requires both dated CSVs in DATA_DIR')
    else: print('Experimental CSVs not found; continuing without experimental comparison.')

    DEMO_SMILES={
        'Benzene':'c1ccccc1','Hexane':'CCCCCC','Ethanol':'CCO','Glycerol':'OCC(O)CO',
        'Phenol':'Oc1ccccc1','Caffeine':'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
        'Aspirin':'CC(=O)Oc1ccccc1C(=O)O','Ibuprofen':'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
        'Octanol':'CCCCCCCCO'}
    # No charged acetate: ionic transfer is not implemented.
    input_failures=[]; input_ids={}; SMILES={}
    if LIGAND_SOURCE=='demo':
        names=list(DEMO_SMILES) if DEMO_NAMES is None else list(DEMO_NAMES)
        SMILES={name:SMILES_OVERRIDES.get(name,DEMO_SMILES[name]) for name in names[:MAX_LIGANDS]}
    elif LIGAND_SOURCE=='functional':
        candidates=library_table()
        if FUNCTIONAL_FAMILIES is not None:
            missing=set(FUNCTIONAL_FAMILIES)-set(candidates.family)
            if missing: raise ValueError(f'Unknown families: {missing}')
            candidates=candidates[candidates.family.isin(FUNCTIONAL_FAMILIES)]
        if FUNCTIONAL_NAMES is not None:
            missing=set(FUNCTIONAL_NAMES)-set(candidates.ligand)
            if missing: raise ValueError(f'Unavailable functional names: {missing}')
            candidates=candidates.set_index('ligand').loc[FUNCTIONAL_NAMES].reset_index()
        if not INCLUDE_FUNCTIONAL_IONIZABLE:
            candidates=candidates[candidates.ionization.eq('neutral')]
        if MAX_MW is not None: candidates=candidates[candidates.MW<=MAX_MW]
        candidates=candidates.iloc[:MAX_LIGANDS]
        SMILES={r.ligand:SMILES_OVERRIDES.get(r.ligand,r.SMILES) for r in candidates.itertuples(index=False)}
    elif LIGAND_SOURCE=='benchmark':
        import requests
        cache_file=DATA_DIR/'pubchem_smiles_cache.json'
        smiles_cache=json.loads(cache_file.read_text()) if cache_file.exists() else {}
        def get_smiles(cid):
            cid=str(int(cid))
            if cid not in smiles_cache:
                url=f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/SMILES/TXT'
                for attempt in range(3):
                    try:
                        r=requests.get(url,timeout=25); r.raise_for_status(); s=r.text.strip()
                        if Chem.MolFromSmiles(s) is None: raise ValueError('Invalid SMILES')
                        smiles_cache[cid]=s; cache_file.write_text(json.dumps(smiles_cache,indent=2)); time.sleep(.25); break
                    except (requests.RequestException,ValueError):
                        if attempt==2: raise
                        time.sleep(2**attempt)
            return smiles_cache[cid]
        candidates=benchmark_df.copy()
        if MAX_MW is not None: candidates=candidates.loc[candidates.MW<=MAX_MW]
        if BENCHMARK_NAMES is not None: candidates=candidates.loc[candidates.match_name.isin(map(normalize_name,BENCHMARK_NAMES))]
        candidates=candidates.sort_values(['MW','molecule_id']).head(MAX_LIGANDS if MAX_LIGANDS is not None else len(candidates))
        for row in tqdm(candidates.itertuples(index=False),total=len(candidates),desc='Molecular structures',disable=not SHOW_PROGRESS):
            try:
                name=row.ligand
                if name in SMILES: raise ValueError('Duplicate name; resolve molecule IDs manually')
                s=SMILES_OVERRIDES[name] if name in SMILES_OVERRIDES else get_smiles(row.pubchem)
                m=Chem.MolFromSmiles(s)
                if m is None or len(Chem.GetMolFrags(m))!=1: raise ValueError('Invalid/multifragment structure')
                if any(a.GetFormalCharge()!=0 for a in m.GetAtoms()): raise ValueError('Charged atom present; supply verified neutral-form SMILES if appropriate')
                SMILES[name]=s; input_ids[name]=int(row.molecule_id)
            except Exception as e: input_failures.append({'ligand':row.ligand,'reason':str(e)})
    else: raise ValueError('Unknown LIGAND_SOURCE')
    print('Selected inputs:',list(SMILES)); display(pd.DataFrame(input_failures))
    if not SMILES: raise ValueError('No selected structures; check benchmark filters or SMILES overrides.')

    def setup_ligand(smiles, seed=42, n_confs=8):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError('Expected one valid molecule')
        mol = Chem.AddHs(mol)
        ep = AllChem.ETKDGv3(); ep.randomSeed = int(seed); ep.numThreads = 1
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=ep))
        if not ids: raise ValueError('Embedding failed')
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            raise ValueError('Missing MMFF94 parameters')
        opt = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000,
                                               mmffVariant='MMFF94', nonBondedThresh=100.)
        conformers = []
        for cid, (status,E) in zip(ids,opt):
            R = mol.GetConformer(int(cid)).GetPositions()
            R -= R.mean(axis=0)
            if status == 0 and np.isfinite(E):
                conformers.append(dict(id=int(cid),R=R,E=float(E)))
        if not conformers: raise ValueError('No converged conformers')
        conformers.sort(key=lambda c:c['E'])
        best = conformers[0]
        work=Chem.Mol(mol); work.RemoveAllConformers()
        conf=Chem.Conformer(work.GetNumAtoms()); conf.Set3D(True)
        for i,xyz in enumerate(best['R']): conf.SetAtomPosition(i,xyz.tolist())
        work.AddConformer(conf,assignId=True)
        props=AllChem.MMFFGetMoleculeProperties(work,mmffVariant='MMFF94')
        ff=AllChem.MMFFGetMoleculeForceField(work,props,nonBondedThresh=100.)
        heavy=np.array([a.GetIdx() for a in work.GetAtoms() if a.GetAtomicNum()>1],int)
        return dict(mol=work,R=best['R'].copy(),ff=ff,mmff_props=props,
                    conformers=conformers,heavy_idx=heavy,
                    charge=Chem.GetFormalCharge(work),smiles=smiles)


    def place_ligand(ligand, depth=initial_depth):
        R=ligand['R'].copy()+[0.,0.,depth]
        if not np.all((R>=box_lo)&(R<=box_hi)): raise ValueError('Ligand outside box')
        return R

    ligands,failures={},{}
    for name,smiles in tqdm(SMILES.items(),desc="RDKit preparation",disable=not SHOW_PROGRESS):
        i=list(DEMO_SMILES).index(name) if name in DEMO_SMILES and smiles==DEMO_SMILES[name] else int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],"little")%1000000
        try:
            l=setup_ligand(smiles,seed+i,n_confs)
            if l['charge'] or any(a.GetFormalCharge()!=0 for a in l['mol'].GetAtoms()): raise ValueError('Fixed neutral forms only')
            l['R_initial']=place_ligand(l)
            ligands[name]=l
        except Exception as e: failures[name]=str(e)

    @lru_cache(maxsize=16)
    def fibonacci_sphere(n):
        i=np.arange(n); z=1-2*(i+.5)/n; az=np.pi*(3-np.sqrt(5))*i
        r=np.sqrt(1-z*z)
        return np.column_stack((r*np.cos(az),r*np.sin(az),z))

    def body_coordinates(R):
        R=np.asarray(R,float); X=R-R[0]
        if len(X)<2: return X
        # Stable atom-order tie breaking for nearly equal distances.
        d=np.linalg.norm(X,axis=1); j=np.flatnonzero(d>=d.max()-1e-9)[0]
        if d[j]<1e-12: return X
        e1=X[j]/d[j]; Y=X-(X@e1)[:,None]*e1
        d2=np.linalg.norm(Y,axis=1); k=np.flatnonzero(d2>=d2.max()-1e-9)[0]
        if d2[k]<1e-9: return np.column_stack((X@e1,np.zeros((len(X),2))))
        e2=Y[k]/d2[k]; e3=np.cross(e1,e2)
        return X@np.column_stack((e1,e2,e3))

    def sasa(coords,radii,probe=1.4,n_points=4096):
        X=body_coordinates(coords); r=np.asarray(radii,float)+probe
        if X.shape!=(len(r),3) or not np.isfinite(X).all() or np.any(r<=0): raise ValueError('Invalid geometry')
        u=fibonacci_sphere(n_points); result=np.zeros(len(r))
        delta=X[None,:,:]-X[:,None,:]
        d2=np.einsum('ijk,ijk->ij',delta,delta)
        for i in range(len(r)):
            accessible=np.ones(n_points,bool)
            neighbors=np.flatnonzero((d2[i]<(r+r[i])**2) & (np.arange(len(r))!=i))
            for j in neighbors:
                # |r_i*u - delta_ij|² >= r_j²; evaluate with a vector dot product.
                d=delta[i,j]; projection=u[:,0]*d[0]+u[:,1]*d[1]+u[:,2]*d[2]
                accessible &= (r[i]**2+d2[i,j]-2*r[i]*projection)>=r[j]**2
                if not accessible.any(): break
            result[i]=4*np.pi*r[i]**2*accessible.mean()
        return result


    def make_atoms(ligand,R):
        return [Atom(element=a.GetSymbol().upper(),x=float(p[0]),y=float(p[1]),z=float(p[2])) for a,p in zip(ligand['mol'].GetAtoms(),R)]

    def pp_prepare(ligand):
        atoms=make_atoms(ligand,ligand['R'])
        assign_atom_types(atoms); assign_ionization(atoms,7.4,T,False)
        assign_dipoles(atoms,DIPOLE_TABLE); assign_hbonds(atoms,enabled=True); calculate_asa(atoms)
        heavy=np.array([i for i,a in enumerate(atoms) if a.atom_type!=21],int)
        assert np.array_equal(heavy,ligand['heavy_idx'])
        h=[atoms[i] for i in heavy]
        params={k:np.array([getattr(a,k) for a in h]) for k in ('radius','atom_type','dipole','asaref','charge','charge2','eioniz','hbond','asa')}
        if np.any(params['radius']<=0): raise ValueError('Unsupported radii')
        if np.any(np.isin(params['atom_type'],[9,10])) or np.any(params['charge']!=0): raise ValueError('Fixed neutral forms only')
        ligand['pp_atoms']=atoms; ligand['pp']=params; ligand['asa']=params['asa'].copy()

    NEUTRAL=[n for n,l in ligands.items() if l['charge']==0]
    for name in list(NEUTRAL):
        try: pp_prepare(ligands[name])
        except Exception as e:
            failures[name]=str(e); ligands.pop(name)
    NEUTRAL=list(ligands)

    def dynamic_asa(ligand,R,n_points=1024,method='fast'):
        if method=='fast':
            a=sasa(R[ligand['heavy_idx']],ligand['pp']['radius'],n_points=n_points)
            return np.where(a<.02,0.,a)
        if method!='package': raise ValueError('Unknown ASA method')
        # canonical frame prevents rigid rotation from changing numerical slicing
        X=body_coordinates(R[ligand['heavy_idx']]); atoms=[copy.copy(ligand['pp_atoms'][i]) for i in ligand['heavy_idx']]
        for atom,p in zip(atoms,X): atom.x,atom.y,atom.z=map(float,p)
        calculate_asa(atoms)
        return np.array([a.asa for a in atoms])

    def dynamic_hbonds(ligand,R):
        atoms=[copy.copy(a) for a in ligand['pp_atoms']]
        for atom,p in zip(atoms,R): atom.x,atom.y,atom.z=map(float,p)
        assign_hbonds(atoms,enabled=True)
        return np.array([atoms[i].hbond for i in ligand['heavy_idx']])

    GB_RAD={'H':1.2,'C':1.7,'N':1.55,'O':1.5,'F':1.5,'S':1.8,'Cl':1.7,'Br':1.85,'I':1.98}
    GB_SCALE={'H':.85,'C':.72,'N':.79,'O':.85,'F':.88,'S':.96,'Cl':.8,'Br':.8,'I':.8}
    for name in list(NEUTRAL):
        l=ligands[name]; syms=[a.GetSymbol() for a in l['mol'].GetAtoms()]
        if any(s not in GB_RAD for s in syms):
            if HYDRATION=='obc2': failures[name]='Unsupported GBSA element'; ligands.pop(name)
            continue
        l['gb_radii']=np.array([GB_RAD[s] for s in syms]); l['gb_scale']=np.array([GB_SCALE[s] for s in syms])
        l['q']=np.array([l['mmff_props'].GetMMFFPartialCharge(i) for i in range(len(syms))])
        assert abs(l['q'].sum()-l['charge'])<1e-5
    NEUTRAL=list(ligands)

    def hydration_energy(l,R,mode=HYDRATION):
        if mode=='none': return 0.
        if mode!='obc2': raise ValueError('Unknown hydration mode')
        rad=l['gb_radii']; rho=rad-.09; q=l['q']; sr=l['gb_scale']*rho
        d2=np.sum((R[:,None,:]-R[None,:,:])**2,axis=2)
        off=~np.eye(len(rad),dtype=bool)
        if np.any(d2[off]<1e-8): return np.inf
        d=np.sqrt(np.where(off,d2,1.)); U=d+sr[None,:]; L=np.maximum(rho[:,None],abs(d-sr[None,:]))
        correction=2*(1/rho[:,None]-1/L)*(sr[None,:]-d>rho[:,None])
        I=.5*(1/L-1/U+.25*(1/U**2-1/L**2)*(d-sr[None,:]**2/d)+.5*np.log(L/U)/d+correction)
        I=np.where(off & (U>rho[:,None]),I,0.).sum(axis=1)
        psi=I*rho
        B=1/(1/rho-np.tanh(psi-.8*psi**2+4.85*psi**3)/rad)
        BB=B[:,None]*B[None,:]; f=np.sqrt(d2+BB*np.exp(-d2/(4*BB)))
        polar=-.5*332.06371*(1-1/78.4)*np.sum(q[:,None]*q[None,:]/f)
        # 28.3919551 kJ/mol/nm² -> kcal/mol/Å² (ACE coefficient includes 4*pi)
        nonpolar=(28.3919551/418.4)*np.sum((rad+1.4)**2*(rad/B)**6)
        return float(polar+nonpolar)

    def transfer_terms(l,R,asa,hbond,lookup='linear'):
        p=l['pp']; z=R[l['heavy_idx'],2]; active=asa>0
        # One shared interpolation lookup per pose, vectorized over heavy atoms.
        types=p['atom_type'].astype(int); grid=profile.z
        if lookup=='index':
            idx=np.clip(((z+50)*100).astype(np.int32),0,len(grid)-1)
            def take(v): return np.where((z>=-50)&(z<=50),v[idx] if v.ndim==1 else v[types,idx],0.)
        elif lookup=='linear':
            idx=np.clip(np.searchsorted(grid,z,side='right')-1,0,len(grid)-2)
            frac=(z-grid[idx])/(grid[idx+1]-grid[idx]); inside=(z>=grid[0])&(z<=grid[-1])
            def take(v):
                a,b=(v[idx],v[idx+1]) if v.ndim==1 else (v[types,idx],v[types,idx+1])
                return np.where(inside,a+frac*(b-a),0.)
        else: raise ValueError(lookup)
        scale=np.minimum(1.,np.divide(asa,p['asaref'],out=np.zeros_like(asa),where=p['asaref']>0))
        shell=np.sum(take(profile.sig)*asa)
        dipole=np.sum(take(profile.edip)*p['dipole']*scale*active)
        hb=np.sum(take(profile.ehbond)*(hbond!=0)*active)
        extra=np.sum(take(profile.eclm)*p['charge2']*active)
        return dict(shell=float(shell),dipole=float(dipole),hbond=float(hb),extra=float(extra),transfer=float(shell+dipole+hb+extra))

    def center_at(l,R,z):
        c=R[l['heavy_idx']].mean(axis=0)
        return R-c+np.array([0.,0.,z])

    def depth_of(l,R): return float(R[l['heavy_idx'],2].mean())

    def mmff_energy(l,R): return float(l['ff'].CalcEnergy(np.asarray(R,float).ravel().tolist()))

    def energy(l,R,cfg,cache=None):
        if l['charge']: raise ValueError('Neutral forms only')
        if cache is None:
            asa=dynamic_asa(l,R,cfg.n_asa_points,cfg.asa_method)
            hb=dynamic_hbonds(l,R); mmff=mmff_energy(l,R); hyd=hydration_energy(l,R,cfg.hydration)
        else: asa,hb,mmff,hyd=(cache[k] for k in ('asa','hbflags','mmff','hydration'))
        sol=transfer_terms(l,R,asa,hb)
        return dict(asa=asa,hbflags=hb,mmff=mmff,hydration=hyd,**sol,total=mmff+hyd+sol['transfer'])

    def rdkit_torsions(mol):
        result=[]
        for bond in mol.GetBonds():
            j,k=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
            if bond.IsInRing() or bond.GetBondType()!=Chem.BondType.SINGLE: continue
            if min(mol.GetAtomWithIdx(j).GetAtomicNum(),mol.GetAtomWithIdx(k).GetAtomicNum())<=1: continue
            left=[a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx()!=k]
            right=[a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors() if a.GetIdx()!=j]
            if left and right:
                key=lambda a:(mol.GetAtomWithIdx(a).GetAtomicNum(),-a)
                result.append((max(left,key=key),j,k,max(right,key=key)))
        return result

    def torsion_trial(work,R,torsion,delta):
        conf=work.GetConformer()
        for i,xyz in enumerate(R): conf.SetAtomPosition(i,xyz.tolist())
        angle=rdMolTransforms.GetDihedralRad(conf,*torsion)
        rdMolTransforms.SetDihedralRad(conf,*torsion,angle+delta)
        return conf.GetPositions()


    def stereo_indices(mol):
        return np.asarray([[a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()]
            for i,_ in Chem.FindMolChiralCenters(mol,includeUnassigned=True,includeCIP=False)
            if mol.GetAtomWithIdx(i).GetDegree()==4],dtype=int).reshape(-1,4)

    def stereo_signs(indices,R):
        if not len(indices): return np.empty(0)
        return np.sign(np.linalg.det(R[indices[:,:3]]-R[indices[:,3]][:,None,:]))

    for l in ligands.values():
        l['mc_torsions']=rdkit_torsions(l['mol']); l['stereo_idx']=stereo_indices(l['mol'])
        l['stereo']=stereo_signs(l['stereo_idx'],l['R'])
        l['eligible_conformers']=[c for c in l['conformers'] if np.array_equal(stereo_signs(l['stereo_idx'],c['R']),l['stereo'])]

    @dataclass(frozen=True)
    class MCConfig:
        n_steps:int=1200
        burn:int=300
        thin:int=5
        n_asa_points:int=1024
        asa_method:str='fast'
        hydration:str=HYDRATION
        rotation_deg:float=40.
        torsion_deg:float=40.
        cartesian_A:float=.04
        translation_A:float=1.0
        p_rotate:float=.30
        p_torsion:float=.30
        p_cartesian:float=.15
        p_translate:float=.25
        T_start:float=900.
        T_end:float=150.

    def move_distribution(l,cfg,free_z,rigid):
        moves=['rotation','torsion','cartesian','translation']
        w=np.array([cfg.p_rotate,cfg.p_torsion if l['mc_torsions'] and not rigid else 0.,cfg.p_cartesian if not rigid else 0.,cfg.p_translate if free_z else 0.])
        return moves,np.cumsum(w/w.sum())

    def propose(l,R,work,cfg,rng,distribution):
        moves,cdf=distribution; move=moves[min(3,np.searchsorted(cdf,rng.random(),side='right'))]; z=depth_of(l,R)
        if move=='translation': return R+[0.,0.,rng.normal(0,cfg.translation_A)],move
        if move=='rotation':
            axis=rng.normal(size=3); axis/=np.linalg.norm(axis)
            A=Rotation.from_rotvec(axis*np.deg2rad(rng.uniform(-cfg.rotation_deg,cfg.rotation_deg))).as_matrix()
            return (R-R[l['heavy_idx']].mean(axis=0))@A.T+np.array([0.,0.,z]),move
        elif move=='torsion':
            trial=torsion_trial(work,R,l['mc_torsions'][rng.integers(len(l['mc_torsions']))],np.deg2rad(rng.uniform(-cfg.torsion_deg,cfg.torsion_deg)))
        else:
            trial=R.copy(); trial[rng.integers(len(R))]+=rng.normal(0,cfg.cartesian_A,3)
        return center_at(l,trial,z),move

    def random_start(l,z,rng,restart=0,rigid=False):
        eligible=l['eligible_conformers']
        R=l['R'] if rigid or not eligible else eligible[restart%len(eligible)]['R']
        return center_at(l,R@Rotation.random(random_state=rng).as_matrix().T,z)

    class RunLimit(Exception): pass

    def run_chain(l,z0,cfg,rng,mode='umbrella',k=0.25,R_start=None,rigid=False,deadline=None,progress=None,save_trajectory=True):
        if mode not in ('umbrella','anneal'): raise ValueError('Unknown mode')
        if cfg.n_steps<=0 or cfg.thin<=0 or (mode=='umbrella' and not 0<=cfg.burn<cfg.n_steps): raise ValueError('Invalid MC config')
        if mode=='umbrella' and k<=0: raise ValueError('Need positive umbrella constant')
        free_z=mode=='umbrella'; work=None if rigid else Chem.Mol(l['mol'])
        distribution=move_distribution(l,cfg,free_z,rigid)
        R=center_at(l,l['R'] if R_start is None else R_start,z0)
        cur=energy(l,R,cfg); best=cur.copy(); best_R=R.copy(); trace=[]; coords=[]
        counts={m:0 for m in ['rotation','torsion','cartesian','translation']}; accepted=counts.copy()
        def bias(X): return .5*k*(depth_of(l,X)-z0)**2 if free_z else 0.
        bias_old=bias(R)
        if not np.isfinite(cur["total"]): raise ValueError("Nonfinite starting energy")
        for step in range(1,cfg.n_steps+1):
            if (step==1 or step%50==0) and deadline is not None and perf_counter()>=deadline:
                raise RunLimit("Runtime limit reached; current incomplete chain discarded")
            temp=T if free_z else cfg.T_start*(cfg.T_end/cfg.T_start)**((step-1)/max(cfg.n_steps-1,1))
            trial,move=propose(l,R,work,cfg,rng,distribution); counts[move]+=1
            internal=move in ('torsion','cartesian')
            valid=np.all((trial>=box_lo)&(trial<=box_hi)) and (not internal or np.array_equal(stereo_signs(l['stereo_idx'],trial),l['stereo']))
            if valid:
                new=energy(l,trial,cfg,cache=None if internal else cur); bias_new=bias(trial)
                dE=new['total']+bias_new-cur['total']-bias_old
                if np.isfinite(dE) and np.log(max(rng.random(),1e-300))<min(0.,-dE/(.001987204*temp)):
                    R,cur,bias_old=trial,new,bias_new; accepted[move]+=1
                    if cur['total']<best['total']: best=cur.copy(); best_R=R.copy()
            if step%cfg.thin==0 and (not free_z or step>cfg.burn):
                trace.append(dict(step=step,z=depth_of(l,R),temperature=temp,bias=bias_old,ASA=cur['asa'].sum(),**{x:cur[x] for x in ('mmff','hydration','shell','dipole','hbond','extra','transfer','total')},best_total=best['total']))
                if save_trajectory: coords.append(R.copy())
            if progress is not None and (step%50==0 or step==cfg.n_steps): progress.update(step-progress.n)
        # Recompute best energy to detect stale cache.
        check=energy(l,best_R,cfg)
        assert np.isclose(best['total'],check['total'],atol=1e-5,rtol=0)
        return dict(trace=pd.DataFrame(trace),trajectory=np.array(coords),best=check,best_R=best_R,final_R=R,attempted=counts,accepted=accepted,acceptance=sum(accepted.values())/cfg.n_steps)

    SELECTED=list(ligands)
    if not SELECTED: raise RuntimeError(f'No supported neutral ligands: {failures}')
    ligand_summary=pd.DataFrame([dict(ligand=name,MW=Descriptors.MolWt(l['mol']),atoms=l['mol'].GetNumAtoms(),rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(l['mol'])),mc_torsions=len(l['mc_torsions']),conformers=len(l['eligible_conformers']),ASA=l['asa'].sum()) for name,l in ligands.items()]).set_index('ligand')
    display(ligand_summary.round(3)); print('Preparation failures:',failures)
    parity=[]
    if RUN_VALIDATION:
        for name in tqdm(SELECTED,desc='Energy/ASA parity',disable=not SHOW_PROGRESS):
            try:
                l=ligands[name]; p=l['pp']; R=l['R']; Q=Rotation.from_rotvec([.3,.4,.6]).as_matrix()
                a=dynamic_asa(l,R,ASA_POINTS); b=dynamic_asa(l,R@Q.T+[2,3,5],ASA_POINTS)
                assert np.allclose(a,b), (name,'ASA rigid invariance')
                hyd=hydration_energy(l,R,HYDRATION); assert np.isfinite(hyd)
                assert np.isclose(hyd,hydration_energy(l,R@Q.T+[2,3,5],HYDRATION),atol=1e-8)
                arr=prepare_atom_arrays(l['pp_atoms'],reference_atom_indices=list(range(len(l['heavy_idx']))))
                phi,theta,expected=find_best_orientation_batch(arr,profile,10.)
                row=np.array([-np.cos(phi)*np.sin(theta),np.sin(phi)*np.sin(theta),np.cos(theta)])
                idx=np.argmin(np.sum((ROT_Z-row)**2,axis=1)); X=R.copy(); X[l['heavy_idx'],2]=arr.rotated_z[idx]+10.
                actual=transfer_terms(l,X,p['asa'],p['hbond'],lookup='index')['transfer']
                assert abs(actual-expected)<.03,(name,actual,expected)
                cfg=MCConfig(n_steps=20,burn=5,thin=5,n_asa_points=ASA_POINTS,asa_method=ASA_METHOD,hydration=HYDRATION)
                check=run_chain(l,0.,cfg,np.random.default_rng(123),save_trajectory=False)
                parity.append(dict(ligand=name,package=expected,our_eval=actual,difference=actual-expected,ASA_error=a.sum()-p['asa'].sum(),smoke_acceptance=check['acceptance']))
            except Exception as e:
                failures[name]=f"Validation failed: {e}"
                parity.append(dict(ligand=name,error=str(e)))
        SELECTED=[n for n in SELECTED if n not in failures]
        if not SELECTED: raise RuntimeError(f"All ligands failed validation: {failures}")
        ligand_summary=ligand_summary.loc[SELECTED]
        display(pd.DataFrame(parity).round(5))

    CACHE_REVISION='v5.2'  # bump if changing energy/proposal equations
    ACFG=MCConfig(n_steps=ANNEAL_STEPS,burn=0,thin=max(5,ANNEAL_STEPS//20),n_asa_points=ASA_POINTS,asa_method=ASA_METHOD,hydration=HYDRATION)
    UCFG=MCConfig(n_steps=N_MC_STEPS,burn=N_BURN_IN,thin=THIN,n_asa_points=ASA_POINTS,asa_method=ASA_METHOD,hydration=HYDRATION,rotation_deg=45,torsion_deg=45)

    def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    def geometry_hash(l):
        h=hashlib.sha256()
        for c in l['eligible_conformers']: h.update(np.asarray(c['R'],dtype='<f8').tobytes())
        h.update(np.asarray(l['R'],dtype='<f8').tobytes()); return h.hexdigest()

    LIGAND_SIGNATURES={name:dict(revision=CACHE_REVISION,pypermm=VERSION,rdkit=rdkit.__version__,numpy=np.__version__,smiles=l['smiles'],geometry=geometry_hash(l),temperature=T,dmembr=DMEMBR,box=box.tolist(),seed=SEED) for name,l in ligands.items()}

    def job_spec(stage,name,z=None,rep=None,model=None,rigid=None,cfg=None,k=None):
        return dict(ligand=LIGAND_SIGNATURES[name],stage=stage,name=name,z=z,rep=rep,model=model,rigid=rigid,cfg=asdict(cfg) if cfg else None,k=k,trajectory=SAVE_TRAJECTORY if cfg else None)

    def path_for(spec): return CHECKPOINT_ROOT/spec['stage']/(digest(spec)+'.npz')
    def atomic_npz(path,**arrays):
        path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f: np.savez_compressed(f,**arrays); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)

    def save_chain(path,spec,r):
        best={key:float(val) for key,val in r['best'].items() if key not in ('asa','hbflags')}
        meta=dict(spec=spec,best=best,attempted=r['attempted'],accepted=r['accepted'],acceptance=r['acceptance'],columns=list(r['trace'].columns))
        atomic_npz(path,meta=json.dumps(meta),trace=r['trace'].to_numpy(float),trajectory=r['trajectory'],best_R=r['best_R'],final_R=r['final_R'],asa=r['best']['asa'],hbflags=r['best']['hbflags'])

    def load_chain(path,spec):
        with np.load(path,allow_pickle=False) as a:
            m=json.loads(a['meta'].item()); assert m['spec']==spec,'Checkpoint settings mismatch'
            return dict(trace=pd.DataFrame(a['trace'],columns=m['columns']),trajectory=a['trajectory'],best_R=a['best_R'],final_R=a['final_R'],best={**m['best'],'asa':a['asa'],'hbflags':a['hbflags']},attempted=m['attempted'],accepted=m['accepted'],acceptance=m['acceptance'])

    # Single run budget, starts immediately before the expensive baseline/MC stages.
    run_started=perf_counter(); deadline=None if MAX_RUNTIME_HOURS is None else run_started+3600*MAX_RUNTIME_HOURS
    new_chains=0; cached_chains=0; run_issues=[]
    def check_budget(chain=False):
        if deadline is not None and perf_counter()>=deadline: raise RunLimit('Runtime limit reached')
        if chain and MAX_NEW_CHAINS is not None and new_chains>=MAX_NEW_CHAINS: raise RunLimit('New-chain limit reached')

    def actual_rigid(name,model): return model=='rigid' or (AUTO_RIGID_NO_TORSIONS and not ligands[name]['mc_torsions'])

    def execute_chain(spec,cfg):
        nonlocal new_chains,cached_chains
        p=path_for(spec)
        if RESUME and p.exists():
            try:
                r=load_chain(p,spec); cached_chains+=1; return r
            except Exception as e: print('Invalid checkpoint; recomputing:',p.name,e)
        check_budget(chain=True)
        name=spec['name']; z=spec['z']; rep=spec['rep']; l=ligands[name]; rigid=spec['rigid']
        rng=np.random.default_rng(int(digest({k:v for k,v in spec.items() if k!='trajectory'})[:16],16)); start=random_start(l,z,rng,rep,rigid)
        with tqdm(total=cfg.n_steps,desc=f'{name} {spec["stage"]} z={z:g} r{rep+1}',leave=False,disable=not SHOW_PROGRESS,mininterval=.5) as bar:
            r=run_chain(l,z,cfg,rng,mode=spec['stage'],k=spec['k'] or 0.,R_start=start,rigid=rigid,deadline=deadline,progress=bar if SHOW_PROGRESS else None,save_trajectory=SAVE_TRAJECTORY and spec['stage']=='umbrella')
        if SAVE_CHECKPOINTS: save_chain(p,spec,r)
        new_chains+=1; return r

    modes=(['flexible'] if RUN_FLEXIBLE else [])+(['rigid'] if RIGID_CONTROL else [])
    print('Planned anneal chains:',len(SELECTED)*len(ANNEAL_DEPTHS)*ANNEAL_RESTARTS if RUN_ANNEAL else 0)
    print('Planned umbrella chains:',len(SELECTED)*len(CENTERS)*N_REPLICAS*len(modes) if RUN_UMBRELLA else 0)
    print('Upper bound on MC proposals:',len(SELECTED)*((len(ANNEAL_DEPTHS)*ANNEAL_RESTARTS*ACFG.n_steps if RUN_ANNEAL else 0)+(len(CENTERS)*N_REPLICAS*len(modes)*UCFG.n_steps if RUN_UMBRELLA else 0)))

    permm_results={}; matched_baseline={}
    for matched,enabled in [(False,RUN_BASELINE),(True,RUN_MATCHED_BASELINE)]:
        if not enabled: continue
        target=matched_baseline if matched else permm_results
        for name in tqdm(SELECTED,desc='PyPermm matched' if matched else 'PyPermm baseline',disable=not SHOW_PROGRESS):
            spec=job_spec('baseline_matched' if matched else 'baseline',name); p=path_for(spec)
            try:
                if RESUME and p.exists():
                    try:
                        with np.load(p,allow_pickle=False) as a: target[name]={k:a[k].item() if a[k].ndim==0 else a[k] for k in a.files}
                        continue
                    except Exception as e: print('Invalid baseline cache:',e)
                check_budget(); l=ligands[name]
                if matched:
                    from pypermm.orientation import compute_energy_profile
                    arr=prepare_atom_arrays(l['pp_atoms']); X=l['R'][l['heavy_idx']].T.copy(); X-=X.mean(axis=1,keepdims=True)
                    arr.xyz_centered=np.ascontiguousarray(X); arr.rotated_z=ROT_Z@arr.xyz_centered
                    z,G=compute_energy_profile(arr,profile); r=dict(z=z,energies=G,**calculate_permeability(z,G,l['asa'].sum(),temp=T))
                else:
                    r=run_permm([a.GetSymbol().upper() for a in l['mol'].GetAtoms()],l['R'].tolist(),dmembr=DMEMBR,temperature=T,ph=7.4,swpka=False)
                target[name]={k:np.asarray(r[k]) if k in ('z','energies') else float(r[k]) for k in ('z','energies','asatot','E_bind','logP_BLM','logP_PAMPA','logP_BBB','logP_Caco2') if k in r}
                if SAVE_CHECKPOINTS: atomic_npz(p,**target[name])
            except RunLimit as e: print(e); break
            except KeyboardInterrupt: print('Baseline interrupted; completed results retained'); break
            except Exception as e: run_issues.append(dict(stage='baseline',ligand=name,reason=str(e))); print(name,e)
    if permm_results: display(pd.DataFrame([dict(ligand=n,logP_BLM=r['logP_BLM']) for n,r in permm_results.items()]))

    umbrella_runs={}; anneal_runs={}; anneal_trials={}; diagnostics=[]; anneal_rows=[]
    expected_umbrella=set(); expected_anneal=set(); jobs=[]
    if RUN_UMBRELLA:
        for name in SELECTED:
            for model in modes:
                for z in CENTERS:
                    for rep in range(N_REPLICAS):
                        key=(model,name,float(z),rep); expected_umbrella.add(key)
                        jobs.append((key,job_spec('umbrella',name,float(z),rep,model,actual_rigid(name,model),UCFG,float(K_UMB)),UCFG))
    if RUN_ANNEAL:
        for name in SELECTED:
            for z in ANNEAL_DEPTHS:
                for rep in range(ANNEAL_RESTARTS):
                    key=(name,float(z),rep); expected_anneal.add(key)
                    jobs.append((key,job_spec('anneal',name,float(z),rep,'flexible',actual_rigid(name,'flexible'),ACFG,0.),ACFG))
    # Load existing work even when budget exhausted. No partial chain enters a PMF.
    # Running each ligand consecutively prioritizes getting complete profiles.
    stop_new=False; status_rows=[]; failed_groups=set()
    with tqdm(total=len(jobs),desc='All scheduled chains',disable=not SHOW_PROGRESS,mininterval=.5) as overall:
        for key,spec,cfg in jobs:
            name=spec['name']; stage=spec['stage']; p=path_for(spec); was_cached=cached_chains
            if (stop_new or (stage,name,spec['model']) in failed_groups) and not (RESUME and p.exists()): continue
            try:
                r=execute_chain(spec,cfg)
                if stage=='umbrella': umbrella_runs[key]=r
                else: anneal_trials[key]=r
                overall.update(1); overall.set_postfix(done=overall.n,cached=cached_chains,new=new_chains,ligand=name,refresh=False)
                status_rows.append(dict(stage=stage,ligand=name,model=spec['model'],z=spec['z'],rep=spec['rep'],rigid_geometry=spec['rigid'],status='cached' if cached_chains>was_cached else 'complete'))
            except (RunLimit,KeyboardInterrupt) as e:
                if not stop_new: print(str(e) or 'Interrupted; completed chains are safe.')
                stop_new=True
            except Exception as e:
                run_issues.append(dict(stage=stage,ligand=name,reason=str(e),z=spec['z'],rep=spec['rep'])); print('Chain failed:',key,e)
                # Do not repeat a likely chemistry/numerical failure across every window.
                failed_groups.add((stage,name,spec['model']))
    for (model,name,z,rep),r in umbrella_runs.items():
        diagnostics.append(dict(model=model,ligand=name,center=z,replica=rep,rigid_geometry=actual_rigid(name,model),n_samples=len(r['trace']),mean_z=r['trace'].z.mean(),sd_z=r['trace'].z.std(),acceptance=r['acceptance'],**{'accept_'+x:r['accepted'][x]/n if n else np.nan for x,n in r['attempted'].items()}))
    for name,z in sorted(set(key[:2] for key in anneal_trials)):
        trials=[anneal_trials[(name,z,j)] for j in range(ANNEAL_RESTARTS) if (name,z,j) in anneal_trials]
        if len(trials)!=ANNEAL_RESTARTS: continue
        b=min(trials,key=lambda r:r['best']['total']); anneal_runs[(name,z)]=b
        anneal_rows.append(dict(ligand=name,z=z,E=b['best']['total'],ASA=b['best']['asa'].sum(),MMFF=b['best']['mmff'],hydration=b['best']['hydration'],transfer=b['best']['transfer'],acceptance=np.mean([r['acceptance'] for r in trials]),restart_spread=np.ptp([r['best']['total'] for r in trials])))
    anneal_df=pd.DataFrame(anneal_rows); umbrella_diagnostics=pd.DataFrame(diagnostics)
    if len(anneal_df):
        for name,g in anneal_df.groupby('ligand'):
            if len(g)!=len(ANNEAL_DEPTHS): continue
            ref=g.loc[abs(g.z)>=35-1e-8,'E'].min(); anneal_df.loc[g.index,'delta_E_min']=g.E-ref
        if SYMMETRY_MODE=='half':
            mirror=anneal_df.loc[(anneal_df.z<0)&anneal_df.delta_E_min.notna()].copy() if 'delta_E_min' in anneal_df else anneal_df.iloc[:0].copy()
            anneal_df['mirrored']=False; mirror['z']=-mirror.z; mirror['mirrored']=True
            anneal_df=pd.concat([anneal_df,mirror],ignore_index=True).sort_values(['ligand','z'])
    complete_groups={(model,name) for model,name in set(key[:2] for key in expected_umbrella) if all(key in umbrella_runs for key in expected_umbrella if key[:2]==(model,name))}
    status_df=pd.DataFrame([dict(model=model,ligand=name,completed=sum(key[:2]==(model,name) for key in umbrella_runs),required=sum(key[:2]==(model,name) for key in expected_umbrella),ready=(model,name) in complete_groups) for model,name in sorted(set(key[:2] for key in expected_umbrella))])
    print(f'New chains: {new_chains} | cached: {cached_chains} | elapsed: {(perf_counter()-run_started)/60:.1f} min')
    display(status_df); display(pd.DataFrame(run_issues))
    if len(umbrella_diagnostics): display(umbrella_diagnostics.groupby(['model','ligand'])[['acceptance','accept_translation','accept_torsion','accept_cartesian','accept_rotation']].mean().round(3))

    BIN_EDGES=np.arange(-50.,50.0001,.5)

    def wham(series,centers,k,fold=folded):
        return reconstruct_wham(series,centers,k,edges=BIN_EDGES,rt=RT,folded=fold)

    # Independent analytic test: a flat underlying PMF with harmonic umbrella samples.
    test_rng=np.random.default_rng(77); tc=np.arange(-35.,35.1,5.)
    test_series=[test_rng.normal(c,np.sqrt(RT/.15),size=5000) for c in tc]
    test=wham(test_series,tc,.15,fold=False)
    assert test['converged'] and np.nanstd(test['G'][abs(test['z'])<25])<.35
    test_half=wham(test_series[:len(tc)//2+1],tc[:len(tc)//2+1],.15,fold=True)
    assert test_half['converged'] and np.nanstd(test_half['G'][abs(test_half['z'])<25])<.35
    print('Synthetic full and half-PMF WHAM tests passed.')

    def collect(model,name,part='all'):
        keys=[key for key in umbrella_runs if key[:2]==(model,name)]; keys.sort(key=lambda key:(key[2],key[3]))
        series=[]; centers=[]
        for key in keys:
            x=umbrella_runs[key]['trace'].z.to_numpy(); mid=len(x)//2
            series.append(x if part=='all' else x[:mid] if part=='first' else x[mid:]); centers.append(key[2])
        return series,centers

    pmfs={}; pmf_rows=[]; pmf_checks=[]
    for model,name in tqdm(sorted(complete_groups),desc="WHAM",disable=not SHOW_PROGRESS):
        try:
            series,cs=collect(model,name)
            w=wham(series,cs,K_UMB); pmfs[(model,name)]=w
            if SYMMETRY_MODE=='pooled':
                # Independent diagnostic on unpooled, signed samples.
                try:
                    raw_check=wham(series,cs,K_UMB,fold=False)
                    if raw_check['converged']:
                        w['water_delta']=raw_check['water_delta']; w['symmetry_rmse']=raw_check['symmetry_rmse']
                except ValueError: pass
            try:
                a=wham(*collect(model,name,'first'),K_UMB); b=wham(*collect(model,name,'second'),K_UMB)
                core=abs(w['z'])<=15; diff=a['G'][core]-b['G'][core]
                split=float(np.sqrt(np.nanmean(diff**2))) if np.isfinite(diff).any() else np.nan
                if not (a['converged'] and b['converged'] and np.isfinite(diff).all()): split=np.nan
            except ValueError: split=np.nan
            for z,G in zip(w['z'],w['G']): pmf_rows.append(dict(model=model,ligand=name,z=z,PMF=G,symmetry_mode=SYMMETRY_MODE))
            pmf_checks.append(dict(model=model,ligand=name,WHAM_converged=w['converged'],min_overlap=w['overlap'].min(),min_effective_samples=w['effective_samples'].min(),water_delta=w['water_delta'],symmetry_RMSE=w['symmetry_rmse'],split_core_RMSE=split,symmetry_mode=SYMMETRY_MODE))
        except ValueError as e: print(model,name,'WHAM failed:',e)
    pmf_df=pd.DataFrame(pmf_rows); pmf_diagnostics=pd.DataFrame(pmf_checks)
    if len(pmf_diagnostics): display(pmf_diagnostics.round(3))

    def score_profile(z,G,asa,mode='package'):
        z=np.asarray(z,float); G=np.asarray(G,float)
        if len(z)!=len(G) or np.any(np.diff(z)<=0) or asa<=0: raise ValueError('Invalid inputs')
        lo,hi=-15.,16. if mode=='package' else 15.
        grid=np.arange(lo,hi+1e-8,1.) if mode=='package' else np.linspace(lo,hi,121)
        # Ensure every original bin in and bracketing the core is sampled, not just integer points.
        ii=max(0,np.searchsorted(z,lo,side='right')-1); jj=min(len(z),np.searchsorted(z,hi,side='left')+1)
        if z[0]>lo or z[-1]<hi or not np.isfinite(G[ii:jj]).all(): return np.nan
        gg=np.interp(grid,z,G); a=gg/RT
        if mode=='package': logint=logsumexp(a)
        elif mode=='trapezoid':
            weights=np.full(len(grid),grid[1]-grid[0]); weights[[0,-1]]*=.5
            logint=logsumexp(a+np.log(weights))
        else: raise ValueError(mode)
        logP_sigma=-(np.log(asa)+logint)/np.log(10.)
        return 3.669+1.063*logP_sigma

    # Package integration parity test with a known profile
    z0=np.arange(-45.,46.); G0=2*np.exp(-z0**2/100)
    # small difference in gas constant rounding is expected
    assert abs(score_profile(z0,G0,200)-calculate_permeability(z0,G0,200,temp=T)['logP_BLM'])<.005
    rows=[]
    for (model,name),w in pmfs.items():
        l=ligands[name]; asa=l['asa'].sum(); d=pmf_diagnostics[(pmf_diagnostics.model==model)&(pmf_diagnostics.ligand==name)].iloc[0]
        flags=[]
        if not w['converged']: flags.append('WHAM not converged')
        if w['overlap'].min()<.10: flags.append('low overlap')
        if w['effective_samples'].min()<30: flags.append('low ESS')
        if SYMMETRY_MODE=='half': flags.append('symmetry imposed; independent leaflet check unavailable')
        elif not np.isfinite(w['water_delta']): flags.append('raw leaflet diagnostic unavailable')
        if abs(w['water_delta'])>1: flags.append('water mismatch')
        if w['symmetry_rmse']>1: flags.append('asymmetry')
        if not np.isfinite(d.split_core_RMSE) or d.split_core_RMSE>1: flags.append('split mismatch')
        allowed=w['converged'] and np.all(w['overlap']>0)
        logp=score_profile(w['z'],w['G'],asa) if allowed else np.nan
        trap=score_profile(w['z'],w['G'],asa,'trapezoid') if allowed else np.nan
        if not np.isfinite(logp): flags.append('missing/disconnected core')
        base=permm_results.get(name,{}).get('logP_BLM',np.nan)
        rows.append(dict(model=model,ligand=name,rigid_geometry=actual_rigid(name,model),ASA_reference=asa,logP_BLM=logp,P_cm_s=10**logp,logP_trapezoid=trap,PyPermm_logP_BLM=base,delta_logP=logp-base,matched_center_logP=matched_baseline.get(name,{}).get('logP_BLM',np.nan),symmetry_mode=SYMMETRY_MODE,quality='; '.join(flags) or 'preliminary checks passed'))
    permeability_df=pd.DataFrame(rows)

    if len(permeability_df): display(permeability_df.round(4))

    def resolve_molecule(name):
        if molecules.empty: return None
        matches=molecules.loc[molecules.id.eq(input_ids[name])] if name in input_ids else molecules.loc[molecules.match_name.eq(normalize_name(name))]
        return matches.iloc[0] if len(matches)==1 else None

    def protonation_info(name):
        if name in PKA_OVERRIDES:
            kind,pka=PKA_OVERRIDES[name]; pka=float(pka)
            if kind not in ('acid','base') or not np.isfinite(pka): raise ValueError('Invalid pKa override for '+name)
            return kind,pka,'manual override (verify aqueous pKa)'
        row=resolve_molecule(name)
        if row is None:
            if catalog_kind.get(name)=='neutral' or name in ('Benzene','Hexane','Ethanol','Glycerol','Octanol'): return 'neutral',np.nan,'curated nominal neutral form; near physiological pH'
            return 'unknown',np.nan,'no unique database match or override'
        group=str(row.group_name_cache).strip().lower()
        if group=='neutral' and catalog_kind.get(name,'neutral')=='neutral': return 'neutral',np.nan,'database neutral classification'
        pka=pd.to_numeric(row.pKa,errors='coerce')
        if USE_DATABASE_SINGLE_PKA and group in ('acid','acids','base','bases') and np.isfinite(pka):
            return ('acid' if group.startswith('acid') else 'base'),float(pka),'database scalar pKa; monoprotic assumption'
        return 'unknown',np.nan,'unsupported or ambiguous ionization / missing pKa'

    def log_neutral_fraction(ph,kind,pka):
        if kind=='neutral': return 0.
        if kind not in ('acid','base') or not np.isfinite(pka): return np.nan
        x=(ph-pka if kind=='acid' else pka-ph)*np.log(10.)
        return float(-np.logaddexp(0.,x)/np.log(10.))

    assert np.isclose(log_neutral_fraction(4.9,'acid',4.9),np.log10(.5))
    assert np.isclose(log_neutral_fraction(7.4,'acid',4.9),-2.501371,atol=1e-5)
    assert log_neutral_fraction(7.4,'base',9.2)<-1.8
    protonation_df=pd.DataFrame([dict(ligand=name,kind=kind,pKa=pka,source=source) for name in SELECTED for kind,pka,source in [protonation_info(name)]])
    display(protonation_df)
    ph_rows=[]
    for r in permeability_df.itertuples(index=False):
        kind,pka,source=protonation_info(r.ligand)
        for ph in TARGET_PH:
            lf=log_neutral_fraction(ph,kind,pka)
            ph_rows.append(dict(ligand=r.ligand,model=r.model,pH=ph,kind=kind,pKa=pka,pKa_source=source,neutral_fraction=10**lf,logP0=r.logP_BLM,logP_apparent=r.logP_BLM+lf,PyPermm_logP_apparent=r.PyPermm_logP_BLM+lf,quality=r.quality))
    ph_df=pd.DataFrame(ph_rows)
    if len(ph_df): display(ph_df.round(4))

    def calculate_metrics(y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        mask = np.isfinite(y_true) & np.isfinite(y_pred)

        y = y_true[mask]
        p = y_pred[mask]

        if len(y) == 0:
            return {"N": 0}

        residuals = p - y
        ss_total = np.sum((y - y.mean())**2)

        valid_corr = (
            len(y) >= 3
            and np.std(y) > 0
            and np.std(p) > 0
        )

        r = pearsonr(y, p)[0] if valid_corr else np.nan

        return {
            "N": len(y),
            "RMSE": np.sqrt(np.mean(residuals**2)),
            "MAE": np.mean(np.abs(residuals)),
            "Bias": np.mean(residuals),
            "R2": (
                1 - np.sum(residuals**2) / ss_total
                if ss_total > 0 else np.nan
            ),
            "Pearson_r": r,
            "Pearson_r2": r**2,
            "Spearman_r": (
                spearmanr(y, p)[0] if valid_corr else np.nan
            )
        }



    comparison_df=pd.DataFrame(); comparison_metrics=pd.DataFrame(); baseline_metrics=pd.DataFrame()
    if len(benchmark_df):
        baseline_metrics=pd.DataFrame([calculate_metrics(benchmark_df.Experimental_logP,benchmark_df.PerMM_logP)],index=['PerMM database: all eligible compounds'])
        display(baseline_metrics.round(4))
        # Match by ID for benchmark inputs; unique normalized name only for demo.
        rows=[]
        for r in permeability_df.to_dict('records'):
            name=r['ligand']; match=benchmark_df.loc[benchmark_df.molecule_id.eq(input_ids[name])] if name in input_ids else benchmark_df.loc[benchmark_df.match_name.eq(normalize_name(name))]
            if len(match)!=1: continue
            exp=match.iloc[0].to_dict(); exp.pop('ligand',None)
            rows.append({**exp,**r,'MC_logP':r['logP_BLM'],'Local_PyPermm_logP':r['PyPermm_logP_BLM']})
        comparison_df=pd.DataFrame(rows)
        if len(comparison_df):
            comparison_df['PerMM_error']=comparison_df.PerMM_logP-comparison_df.Experimental_logP
            comparison_df['MC_error']=comparison_df.MC_logP-comparison_df.Experimental_logP
            comparison_df['Improvement']=comparison_df.PerMM_error.abs()-comparison_df.MC_error.abs()
            metric_rows=[]
            for model,g in comparison_df.groupby('model'):
                methods=['PerMM_logP','Local_PyPermm_logP','MC_logP']; common=g.dropna(subset=['Experimental_logP']+methods)
                for method in methods: metric_rows.append(dict(model=model,method=method,**calculate_metrics(common.Experimental_logP,common[method])))
            comparison_metrics=pd.DataFrame(metric_rows)
            display(comparison_df[['ligand','model','Experimental_logP','PerMM_logP','Local_PyPermm_logP','MC_logP','Improvement','quality']].round(4)); display(comparison_metrics.round(4))
        else: print('No completed MC predictions matched eligible experimental measurements.')
    else: print('No experimental dataset loaded.')


    # Include the complete catalog in results and identify each selected compound's family.
    family_map=catalog_df.family.to_dict()
    for df in [ligand_summary,permeability_df,pmf_diagnostics,comparison_df,ph_df,status_df]:
        if 'ligand' in df.columns: df['family']=df.ligand.map(family_map).fillna('Other')
    ligand_summary['family']=ligand_summary.index.to_series().map(family_map).fillna('Other')
    baseline_rows=[]
    for label, collection in [('PyPermm',permm_results),('PyPermm matched',matched_baseline)]:
        for name,r in collection.items():
            baseline_rows.extend(dict(ligand=name,baseline=label,z=z,energy=G) for z,G in zip(r['z'],r['energies']))
    hist_rows=[]
    for model,name in sorted(complete_groups):
        series,cs=collect(model,name)
        for c in np.unique(cs):
            x=np.concatenate([a for a,b in zip(series,cs) if b==c]); h,_=np.histogram(x,bins=BIN_EDGES)
            density=h/(max(1,h.sum())*np.diff(BIN_EDGES))
            hist_rows.extend(dict(model=model,ligand=name,center=c,z=z,count=n,density=d) for z,n,d in zip((BIN_EDGES[:-1]+BIN_EDGES[1:])/2,h,density))
    tables={'library':library_table(),'ligands':ligand_summary.reset_index(),'status':status_df,'anneal':anneal_df,'umbrella_diagnostics':umbrella_diagnostics,'pmf':pmf_df,'pmf_diagnostics':pmf_diagnostics,'permeability':permeability_df,'protonation':protonation_df,'pH_permeability':ph_df,'experimental_benchmark':benchmark_df,'experimental_measurements_used':exp_blm,'experimental_comparison':comparison_df,'experimental_metrics':comparison_metrics,'database_metrics':baseline_metrics.reset_index(),'failures':pd.DataFrame(input_failures+[dict(ligand=k,reason=v) for k,v in failures.items()]+run_issues),'validation':pd.DataFrame(parity),'baseline_profiles':pd.DataFrame(baseline_rows),'umbrella_histograms':pd.DataFrame(hist_rows)}
    out=None
    if SAVE_RESULTS:
        from datetime import datetime
        out=OUTPUT_ROOT/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True,exist_ok=True)
        for name,df in tables.items(): df.to_csv(out/f'{name}.csv',index=False)
        manifest=dict(settings=opts,revision=CACHE_REVISION,selected=SELECTED,smiles=SMILES,centers=CENTERS.tolist(),umbrella=asdict(UCFG),anneal=asdict(ACFG),versions=dict(pypermm=VERSION,rdkit=rdkit.__version__,numpy=np.__version__),new_chains=new_chains,cached_chains=cached_chains)
        (out/'settings.json').write_text(json.dumps(manifest,indent=2,default=str))
        print('Analysis:',out.resolve()); print('Reusable chain data:',CHECKPOINT_ROOT.resolve())
    return dict(tables=tables,output_dir=out,new_chains=new_chains,cached_chains=cached_chains,settings=opts)


def load_results(path):
    """Read a saved run's CSVs; no MC or PyPermm required."""
    path=Path(path)
    if not (path/'settings.json').is_file(): raise FileNotFoundError(f'No saved run at {path}')
    tables={}
    for p in path.glob('*.csv'):
        try: tables[p.stem]=pd.read_csv(p)
        except pd.errors.EmptyDataError: tables[p.stem]=pd.DataFrame()
    return dict(tables=tables,output_dir=path,manifest=json.loads((path/'settings.json').read_text()))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,required=True,help='JSON file of settings overrides')
    args=parser.parse_args()
    run_simulations(json.loads(args.settings.read_text()))
