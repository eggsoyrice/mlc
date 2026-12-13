"""Export saved PerMM v7 results as a single long CSV and GPT-readable README.
Usage in notebook: export_team_results(result, output_dir='PerMM_team_results')
Or: python export_permm_team.py path/to/saved/run --output PerMM_team_results
Place README_PerMM_results.md beside this script. No simulation calls are made.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEY = ['ligand', 'model']

def export_team_results(result, output_dir='PerMM_team_results'):
    if isinstance(result, (str, Path)):
        path = Path(result)
        manifest = json.loads((path/'settings.json').read_text(encoding='utf-8'))
        tables = {}
        for p in path.glob('*.csv'):
            try: tables[p.stem] = pd.read_csv(p)
            except pd.errors.EmptyDataError: tables[p.stem] = pd.DataFrame()
    else:
        tables = result['tables']
        path = result.get('output_dir')
        manifest = result.get('manifest', {})
        if path is not None and (Path(path)/'settings.json').exists():
            manifest = json.loads((Path(path)/'settings.json').read_text(encoding='utf-8'))
    if not manifest:
        raise ValueError('Saved settings.json required to preserve exact run provenance. Use the saved run folder.')
    def table(name):
        return tables.get(name, pd.DataFrame()).copy()
    def join(left, right, keys, columns=None):
        if right.empty: return left
        keep = keys + [c for c in (columns if columns is not None else right.columns) if c not in keys and c not in left.columns and c in right.columns]
        return left.merge(right[keep], on=keys, how='left', validate='many_to_one')
    pmf = table('pmf')
    status = table('status')
    perm = table('permeability')
    diag = table('pmf_diagnostics')
    smiles = manifest.get('smiles', {})
    names = set(smiles) | set(manifest.get('selected', []))
    groups = [t[KEY] for t in (pmf, status, perm, diag) if set(KEY).issubset(t.columns)]
    keys = pd.concat(groups, ignore_index=True).drop_duplicates() if groups else pd.DataFrame(columns=KEY)
    for name in sorted(names-set(keys.ligand)):
        keys.loc[len(keys)] = [name, 'unspecified']
    if keys.empty: raise ValueError('No ligand records in saved run.')
    if pmf.empty: pmf = pd.DataFrame(columns=KEY+['z','PMF'])
    if pmf.duplicated(KEY+['z']).any(): raise ValueError('Duplicate PMF depth rows in saved run.')
    df = keys.merge(pmf, on=KEY, how='left', validate='one_to_many')
    for t in (perm, diag, status): df = join(df, t, KEY)
    lib = table('library')
    props = pd.DataFrame({'ligand': sorted(set(keys.ligand))})
    props = join(props, lib, ['ligand'])
    if 'SMILES' not in props: props['SMILES'] = np.nan
    props['SMILES'] = props.ligand.map(smiles).combine_first(props.SMILES)
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
    for i, s in props.SMILES.items():
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None: continue
        for c,v in dict(MW=Descriptors.MolWt(m),cLogP=Crippen.MolLogP(m),RotB=rdMolDescriptors.CalcNumRotatableBonds(m),TPSA=rdMolDescriptors.CalcTPSA(m),HBD=rdMolDescriptors.CalcNumHBD(m),HBA=rdMolDescriptors.CalcNumHBA(m)).items(): props.loc[i,c]=v
    if 'family' in df: df = df.drop(columns='family')
    df = join(df, props, ['ligand'])
    if 'family' not in df: df['family']='Other'
    df['family']=df.family.fillna('Other')
    df=join(df,table('ligands'),['ligand'])
    df=join(df,table('protonation'),['ligand'])
    df=join(df,table('experimental_comparison'),KEY,['molecule_id','pubchem','Experimental_logP','Experimental_SD','n_measurements','lipid_compositions','PerMM_logP','PerMM_error','MC_error','Improvement'])
    ph=table('pH_permeability')
    if not ph.empty:
        for val in ('neutral_fraction','logP_apparent','PyPermm_logP_apparent'):
            if val not in ph: continue
            wide=ph.pivot(index=KEY,columns='pH',values=val)
            wide.columns=[f'{val}_pH_{float(p):g}' for p in wide.columns]
            df=join(df,wide.reset_index(),KEY)
    base=table('baseline_profiles')
    for label,col in [('PyPermm','PyPermm_energy_interp'),('PyPermm matched','matched_PyPermm_energy_interp')]:
        df[col]=np.nan
        if base.empty: continue
        for name,g in base[base.baseline.eq(label)].groupby('ligand'):
            g=g.sort_values('z'); x=g.z.to_numpy(float); y=g.energy.to_numpy(float)
            if len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x)<=0): continue
            ix=df.ligand.eq(name)&df.z.notna()
            df.loc[ix,col]=np.interp(df.loc[ix,'z'],x,y,left=np.nan,right=np.nan)
    fail=table('failures')
    if {'ligand','reason'}.issubset(fail):
        reasons=fail.dropna(subset=['ligand','reason']).groupby('ligand').reason.agg(lambda x:'; '.join(dict.fromkeys(map(str,x))))
        df['failure_reason']=df.ligand.map(reasons)
    else: df['failure_reason']=np.nan
    for c in ['logP_BLM','quality','ready','completed','required']:
        if c not in df: df[c]=np.nan
    has_pmf=df.groupby(KEY,dropna=False).PMF.transform(lambda x:np.isfinite(pd.to_numeric(x,errors='coerce')).any())
    valid_perm=np.isfinite(pd.to_numeric(df.logP_BLM,errors='coerce'))
    df['result_status']=np.select([valid_perm,has_pmf,df.failure_reason.notna(),df.ready.eq(True)],['permeability_available','PMF_only','recorded_failure','chains_complete_no_PMF'],default='incomplete_or_not_run')
    first=KEY+['family','SMILES','z','PMF','logP_BLM','result_status','quality']
    df=df[first+[c for c in df if c not in first]].sort_values(KEY+['z'],na_position='last')
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'PerMM_team_results.csv',index=False)
    # Do not disclose machine-specific filesystem paths or full local settings unnecessarily.
    s=manifest.get('settings',{})
    settings_keys=['PRESET','LIGAND_SOURCE','SYMMETRY_MODE','T','DMEMBR','HYDRATION','ASA_METHOD','SEED','seed','n_confs','CUSTOM_K_UMB','CUSTOM_WINDOW_SPACING','CUSTOM_REPLICAS','RUN_ANNEAL','RUN_BASELINE','RUN_MATCHED_BASELINE','RUN_FLEXIBLE','RIGID_CONTROL','AUTO_RIGID_NO_TORSIONS','TARGET_PH','USE_DATABASE_SINGLE_PKA','PKA_OVERRIDES','BLM_ID','ALLOWED_LIPIDS','INCLUDE_IONIZABLE_NEUTRAL_FORMS']
    meta={k:manifest[k] for k in ['revision','versions','centers','umbrella','anneal','new_chains','cached_chains'] if k in manifest}
    meta['settings']={k:s[k] for k in settings_keys if k in s}
    # Derive actual replica count from required chains / window count when possible.
    if len(status) and len(meta.get('centers',[])):
        meta['scheduled_replicas_per_window']=sorted(set((status.required/len(meta['centers'])).astype(float)))
    summary=df.drop_duplicates(KEY)
    counts=summary.result_status.value_counts().to_dict()
    text=(Path(__file__).with_name('README_PerMM_results.md')).read_text(encoding='utf-8')
    text+='\n## Actual exported run (automatically generated)\n\n'
    text+=f'- CSV rows: {len(df)}\n- Unique ligands: {df.ligand.nunique()}\n- Ligand/model pairs: {len(summary)}\n- Status counts by ligand/model: {counts}\n'
    text+='\n```json\n'+json.dumps(meta,indent=2,default=str)+'\n```\n'
    (out/'README.md').write_text(text,encoding='utf-8')
    print('Saved:', (out/'PerMM_team_results.csv').resolve())
    print('Saved:', (out/'README.md').resolve())
    print('Unique ligands:',df.ligand.nunique(), '| Status:',counts)
    return df

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_folder',type=Path)
    p.add_argument('--output',default='PerMM_team_results')
    a=p.parse_args(); export_team_results(a.run_folder,a.output)
