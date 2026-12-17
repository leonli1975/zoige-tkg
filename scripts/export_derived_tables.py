#!/usr/bin/env python3
"""Regenerate the de-identified derived CSV tables in data/derived/."""
import os, sys, csv, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'cluster'))

from src.kg_data import (build_temporal_kg, enrich_kg, build_id_mappings,
                         build_tensor_data, BIRD_SPECIES, POWER_LINES, MEASURES)
import experiments_revision as er

OUT = ROOT / 'data' / 'derived'
OUT.mkdir(parents=True, exist_ok=True)

kg = enrich_kg(build_temporal_kg())
e2i, r2i, i2e, i2r = build_id_mappings(kg)
ts, _, _ = build_tensor_data(kg, e2i, r2i)

# --- entity catalogue + provenance ---
fault_primary = {'fault_body_shorting','fault_droppings_flashover',
                 'fault_nest_shorting','fault_perching'}
def classify(name):
    if name in BIRD_SPECIES: return ('Bird species','SURV')
    if name in POWER_LINES: return ('Power line','OPS')
    if name in MEASURES: return ('Mitigation measure','OPS')
    if name in fault_primary: return ('Fault type','OPS')
    if name in ('fault_flocking','fault_behavior_tracking'): return ('Fault/target node','OPS')
    if name.startswith('hab_'): return ('Habitat','SURV')
    if name.startswith('elev_') or name.startswith('val_'): return ('Elevation','SURV')
    if name.startswith('season_'): return ('Season','SURV')
    if name == 'reg_zoige': return ('Study area','STUDY')
    if name.startswith('risk_'): return ('Risk label','DER')
    if name.startswith('volt_') or name.startswith('meas_type_'): return ('Asset attribute','DER')
    if name.startswith(('res_','size_','prot_','behavior_','flyway','corridor')):
        return ('Ecological attribute','SURV/DER')
    return ('Other','?')

with open(OUT/'entities.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['entity_id','class','provenance'])
    for name in sorted(e2i, key=lambda n:(classify(n)[0],n)):
        w.writerow([name,*classify(name)])

# --- relation inventory ---
rel_cat = {
 'threatens':'Threat/fault','nests_on':'Threat/fault','causes':'Threat/fault',
 'occupies_nest':'Threat/fault','has_fault':'Threat/fault',
 'present_in':'Temporal/spatial','migrates_through':'Temporal/spatial',
 'peak_season':'Temporal/spatial','located_in':'Temporal/spatial',
 'at_elevation':'Temporal/spatial','on_flyway':'Temporal/spatial',
 'is_migration_corridor':'Temporal/spatial',
 'competes_with':'Biotic interaction','supports':'Biotic interaction','near_habitat':'Biotic interaction',
 'inhabits':'Habitat/elevation','occupies_elevation':'Habitat/elevation',
 'has_elev_min':'Habitat/elevation','has_elev_max':'Habitat/elevation',
 'elev_range_lo':'Habitat/elevation','elev_range_hi':'Habitat/elevation',
 'has_residency':'Species trait','has_body_size':'Species trait','has_protection':'Species trait',
 'has_flight_behavior':'Species trait','has_collision_risk_factor':'Species trait',
 'has_collision_risk':'Risk/context','has_wetland_congestion_risk':'Risk/context',
 'has_congregation_risk':'Risk/context','is_flagship_species':'Risk/context',
 'has_voltage':'Infrastructure','has_type':'Infrastructure','deployed_on':'Infrastructure',
 'targets_fault':'Infrastructure','mitigates':'Infrastructure'
}
fact = Counter(r for _,r,_,_,_ in kg)
entries = Counter(i2r[r] for _,r,_,_ in ts)
with open(OUT/'relations.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['relation','category','facts','tensor_entries'])
    for r in sorted(fact, key=lambda x:(rel_cat[x],x)):
        w.writerow([r, rel_cat[r], fact[r], entries[r]])
    w.writerow(['TOTAL','',sum(fact.values()),sum(entries.values())])

# --- full de-identified KG facts ---
with open(OUT/'kg_facts.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['head','relation','tail','tb_index','te_index','is_static'])
    for h,r,t,tb,te in kg:
        w.writerow([h,r,t,'' if tb is None else tb,'' if te is None else te, int(tb is None and te is None)])

# --- line features (full and planning-time) ---
feat = er.build_features(e2i, i2e)
plan = er.planning_features(feat, e2i, i2e)
line_order = ['line_ruozhen','line_ruotang','line_anmai','line_aji','line_heishang',
              'line_heize','line_heimai','line_ruoa','line_ehu','line_manqiong','line_manka']
with open(OUT/'line_features.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['line']+[f'v{i}_full' for i in range(12)]+[f'v{i}_planning' for i in range(12)])
    for line in line_order:
        eid=e2i[line]
        w.writerow([line]+[f'{x:.6f}' for x in feat[eid]]+[f'{x:.6f}' for x in plan[eid]])

# --- derived de-identified annual fault table ---
annual_rows = [
    ['Ruozhen 110kV', 9,9,8,5,4,3,0,0],
    ['Other 110kV (aggregate)', 7,8,7,4,4,4,1,0],
]
with open(OUT/'annual_faults.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['line','2017','2018','2019','2020','2021','2022','2023','2024'])
    w.writerows(annual_rows)

print('wrote derived tables to', OUT)
