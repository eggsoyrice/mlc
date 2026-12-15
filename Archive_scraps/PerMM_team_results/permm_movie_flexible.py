"""Render actual PerMM MC frames as a presentation MP4. Requires v7 permm_mc.py.
Independent umbrella windows are clips, not a physical-time permeation trajectory.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def load_movie_chains(root, name='Benzene'):
    """Read saved coordinate frames and their corresponding trace rows."""
    clips = []
    for path in sorted((Path(root)/'umbrella').glob('*.npz')):
        with np.load(path, allow_pickle=False) as a:
            meta = json.loads(a['meta'].item())
            spec = meta['spec']
            if spec['name'] != name or spec['model'] != 'flexible' or spec['rep'] != 0:
                continue
            xyz = a['trajectory']
            if not xyz.size:
                continue
            trace = pd.DataFrame(a['trace'], columns=meta['columns'])
            if xyz.ndim != 3 or xyz.shape[0] != len(trace) or xyz.shape[-1] != 3:
                raise ValueError(f'Mismatched coordinates/trace in {path}')
            clips.append((float(spec['z']), xyz.copy(), trace))
    clips.sort(key=lambda x: x[0])
    if len({x[0] for x in clips}) != len(clips):
        raise ValueError('Mixed checkpoint settings: use one dedicated movie directory.')
    return clips


def render_movie(clips, pmf, output='Benzene_MC.mp4', *, fps=20,
                 frames_per_window=24, dpi=130, dmembr=30.,
                 name='Benzene', smiles='c1ccccc1'):
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.lines import Line2D
    from rdkit import Chem
    from tqdm.auto import tqdm

    if not clips:
        raise ValueError('No saved coordinate frames.')
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    symbols = np.array([a.GetSymbol() for a in mol.GetAtoms()])
    heavy = symbols != 'H'
    elements = list(dict.fromkeys(symbols))
    palette = {'C':'#334155', 'H':'#ffffff', 'O':'#d74742', 'N':'#3979c3',
               'S':'#e6b43f', 'F':'#54a86c', 'Cl':'#54a86c', 'Br':'#9a5544', 'P':'#e38c45'}
    atom_color = {e:palette.get(e,'#9ca3af') for e in elements}
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    frames = []
    for center, xyz, trace in clips:
        if xyz.shape[1] != mol.GetNumAtoms():
            raise ValueError('Unexpected atom count for selected molecule.')
        indices = np.linspace(0, len(xyz)-1, min(frames_per_window,len(xyz)), dtype=int)
        for i in indices:
            row = trace.iloc[i]
            if not np.isclose(xyz[i,heavy,2].mean(),row.z,atol=1e-6):
                raise ValueError('Coordinate depth and trace depth do not match.')
            frames.append((center, xyz[i], row))
    output = Path(output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() not in ('.mp4','.gif'):
        raise ValueError('Use an .mp4 or .gif output filename.')
    if output.suffix.lower() == '.mp4' and not animation.writers.is_available('ffmpeg'):
        try:
            import imageio_ffmpeg
            plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as e:
            raise RuntimeError('Install imageio-ffmpeg, or choose a .gif filename.') from e

    fig = plt.figure(figsize=(12,7),facecolor='white')
    gs = fig.add_gridspec(2,2,width_ratios=(1,1.65),height_ratios=(1.05,1),wspace=.31,hspace=.44)
    ax = fig.add_subplot(gs[:,0]); zoom=fig.add_subplot(gs[0,1],projection='3d'); prof=fig.add_subplot(gs[1,1])
    fig.subplots_adjust(left=.09,right=.96,bottom=.12,top=.82)
    fig.suptitle(f'{name} | Monte Carlo sampling in an implicit DOPC membrane',fontsize=17,fontweight='bold',y=.96)
    subtitle=fig.text(.5,.885,'',ha='center',fontsize=11)
    fig.text(.5,.025,'Actual sampled coordinates • independent biased windows • playback is not physical time',ha='center',fontsize=10,color='#4b5563')
    half=dmembr/2
    zmax=max(42.,max(abs(xyz[:,:,2]).max() for _,xyz,_ in clips)+2)
    ax.set_facecolor('#e9f4fb')
    ax.axhspan(-half,half,color='#f3d9a0',alpha=.95)
    for side in [-1,1]:
        ax.axhspan(*sorted([side*half,side*(half+6)]),color='#d1b9e7',alpha=.85)
    ax.axhline(0,color='#9a7432',ls=':',lw=1.1)
    xmax=max(6.,max(abs(xyz[:,:,0]).max() for _,xyz,_ in clips)+1.)
    ax.set(xlim=(-xmax,xmax),ylim=(-zmax,zmax),xlabel='x (Å)',ylabel='Membrane depth z (Å)',title='Membrane cross-section')
    ax.set_xticks([-5,0,5])
    ax.text(-xmax+.4,zmax-3,'Water',fontsize=10,color='#346485')
    ax.text(-xmax+.4,half+3,'Interface',fontsize=9,color='#664682',va='center')
    ax.text(-xmax+.4,-2,'Core',fontsize=9,color='#8e6420')
    ax.text(-xmax+.4,-half-3,'Interface',fontsize=9,color='#664682',va='center')
    ax.text(-xmax+.4,-zmax+3,'Water',fontsize=10,color='#346485')
    marker=ax.axhline(0,color='#3478a4',ls='--',lw=1,alpha=.8)
    # Bonds and atoms are drawn from checkpoint coordinates, not interpolated.
    lines=[ax.plot([],[],color='#374151',lw=2.1,zorder=4)[0] for _ in bonds]
    atoms2d={e:ax.scatter([],[],s=36 if e=='H' else 67,c=atom_color[e],edgecolors='#64748b' if e=='H' else 'white',lw=.7,zorder=5) for e in elements}
    zoom.set_title('Molecular orientation (3D close-up)',pad=0)
    # Fixed limits across all frames; preserve visible conformational changes.
    rmax=max(3.,max(np.linalg.norm(xyz-xyz[:,heavy].mean(axis=1)[:,None,:],axis=2).max() for _,xyz,_ in clips)+.4)
    zoom.set_box_aspect((1,1,1)); zoom.set(xlim=(-rmax,rmax),ylim=(-rmax,rmax),zlim=(-rmax,rmax))
    zoom.set_axis_off(); zoom.view_init(elev=19,azim=-58)
    zl=[zoom.plot([],[],[],color='#475569',lw=2.5)[0] for _ in bonds]
    atoms3d={e:zoom.plot([],[],[],'o',ms=6.5 if e=='H' else 10,mfc=atom_color[e],mec='#64748b' if e=='H' else 'white',mew=.7,ls='none')[0] for e in elements}
    zoom.legend(handles=[Line2D([],[],marker='o',ls='',mfc=atom_color[e],mec='#64748b',label=e) for e in elements],loc='upper right',frameon=False)
    prof.axvspan(-half,half,color='#f3d9a0',alpha=.35)
    prof.axhline(0,color='#999999',lw=.8,ls=':')
    if pmf is not None and len(pmf):
        p=pmf.sort_values('z'); prof.plot(p.z,p.PMF,color='#334155',lw=2,label='Reference PMF')
    prof.set(xlim=(-zmax,zmax),xlabel='Membrane depth (Å)',ylabel='Free energy (kcal/mol)',title='PMF and current sampled depth')
    prof.grid(alpha=.15)
    cursor=prof.axvline(0,color='#1686a3',lw=2,label='Current depth')
    prof.legend(loc='best',fontsize=9)
    # Do not plot instantaneous total energy on a PMF axis: different quantities.
    def update(i):
        center, xyz, r=frames[i]; z=float(r.z)
        subtitle.set_text(f'Independent window: {center:+.0f} Å   |   MC step: {int(r.step):,}   |   depth: {z:+.2f} Å   |   transfer energy: {r.transfer:+.2f} kcal/mol')
        marker.set_ydata([center,center]); cursor.set_xdata([z,z])
        X=xyz-xyz[heavy].mean(axis=0)
        for e in elements:
            mask=symbols==e
            atoms2d[e].set_offsets(xyz[mask][:,[0,2]])
            atoms3d[e].set_data_3d(*X[mask].T)
        for (a,b),l,j in zip(bonds,lines,zl):
            l.set_data(xyz[[a,b],0],xyz[[a,b],2]); j.set_data_3d(*X[[a,b]].T)
        return []
    anim=animation.FuncAnimation(fig,update,frames=len(frames),interval=1000/fps,blit=False,repeat=False)
    writer=(animation.FFMpegWriter(fps=fps,codec='libx264',bitrate=2400,extra_args=['-pix_fmt','yuv420p']) if output.suffix.lower()=='.mp4' else animation.PillowWriter(fps=fps))
    try:
        with tqdm(total=len(frames),desc='Encoding movie',unit='frame') as bar:
            anim.save(str(output),writer=writer,dpi=dpi,progress_callback=lambda i,n:bar.update(max(0,i+1-bar.n)))
    finally:
        plt.close(fig)
    print(f'Saved {output} ({len(frames)/fps:.1f} seconds)')
    return output


def make_molecule_movie(name='Octanol', settings=None, *, study_pmf=None, output=None,
                        steps=1200, burn=300, thin=5, fps=20, frames_per_window=24,
                        runtime_hours=1., root='permm_movie_runs'):
    """Record real MC coordinates for a library or demo molecule and render a movie.
    Full-depth independent umbrellas; short movie simulations are illustrative.
    Existing study PMF, if supplied, is from a separate equilibrium calculation.
    """
    import permm_mc as mc
    from rdkit import Chem
    cfg=mc.default_settings()
    if settings is not None: cfg.update(settings)
    library=mc.library_table().set_index('ligand')
    extra_demo={'Caffeine':'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
                'Aspirin':'CC(=O)Oc1ccccc1C(=O)O',
                'Ibuprofen':'CC(C)Cc1ccc(C(C)C(=O)O)cc1'}
    if name in library.index:
        source=dict(LIGAND_SOURCE='functional',FUNCTIONAL_NAMES=[name],
                    FUNCTIONAL_FAMILIES=None,INCLUDE_FUNCTIONAL_IONIZABLE=True)
        smiles=library.loc[name,'SMILES']
    elif name in extra_demo:
        source=dict(LIGAND_SOURCE='demo',DEMO_NAMES=[name]); smiles=extra_demo[name]
    else:
        raise ValueError(f'{name!r} is not in the functional or demo library. Use mc.library_table() to list names.')
    smiles=cfg.get('SMILES_OVERRIDES',{}).get(name,smiles)
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or any(a.GetFormalCharge() for a in mol.GetAtoms()):
        raise ValueError('The movie engine requires a valid neutral structure.')
    if output is None: output=f'{name.replace(" ","_")}_MC.mp4'
    cfg.update(source)
    cfg.update(PRESET='custom',SYMMETRY_MODE='full',MAX_LIGANDS=1,MAX_MW=None,
               SMILES_OVERRIDES={name:smiles},RUN_BASELINE=False,RUN_MATCHED_BASELINE=False,
               RUN_ANNEAL=False,RUN_UMBRELLA=True,RUN_FLEXIBLE=True,RIGID_CONTROL=False,
               AUTO_RIGID_NO_TORSIONS=False,CUSTOM_WINDOW_SPACING=5.,CUSTOM_K_UMB=.15,
               CUSTOM_REPLICAS=1,CUSTOM_STEPS=int(steps),CUSTOM_BURN=int(burn),
               CUSTOM_THIN=int(thin),SAVE_TRAJECTORY=True,SAVE_CHECKPOINTS=True,RESUME=True,
               SHOW_PROGRESS=True,MAX_RUNTIME_HOURS=runtime_hours,MAX_NEW_CHAINS=None,SAVE_RESULTS=True)
    relevant={k:v for k,v in cfg.items() if k not in ('CHECKPOINT_ROOT','OUTPUT_ROOT','MAX_RUNTIME_HOURS','MAX_NEW_CHAINS','SHOW_PROGRESS')}
    tag=hashlib.sha256(json.dumps(relevant,sort_keys=True,default=str).encode()).hexdigest()[:14]
    root=Path(root)/tag
    cfg.update(CHECKPOINT_ROOT=root/'checkpoints',OUTPUT_ROOT=root/'results')
    result=mc.run_simulations(cfg)
    clips=load_movie_chains(cfg['CHECKPOINT_ROOT'],name=name)
    expected=np.arange(-35.,36.,5.)
    if len(clips)!=len(expected) or not np.allclose([c[0] for c in clips],expected):
        raise RuntimeError(f'Only {len(clips)}/{len(expected)} windows recorded for {name}. Check engine failures or rerun to resume.')
    pmf=None
    if study_pmf is not None and len(study_pmf):
        pmf=study_pmf.loc[study_pmf.ligand.eq(name) & study_pmf.model.eq('flexible')].copy()
    if pmf is None or pmf.empty:
        pmf=result['tables']['pmf']
        if len(pmf): pmf=pmf.loc[pmf.ligand.eq(name) & pmf.model.eq('flexible')].copy()
    return render_movie(clips,pmf,output,fps=fps,frames_per_window=frames_per_window,
                        dmembr=cfg['DMEMBR'],name=name,smiles=smiles)


def make_benzene_movie(settings=None, **kwargs):
    """Compatibility wrapper for older notebooks."""
    return make_molecule_movie('Benzene',settings=settings,**kwargs)
