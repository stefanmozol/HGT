#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import time
import statistics
import os

EXCEL_DIR    = r"C:\Users\Admin\OneDrive - Žilinská univerzita v Žiline\Pracovná plocha\Mathematics článok"
PIPELINE_DIR = r"C:\Users\Admin\OneDrive - Žilinská univerzita v Žiline\Pracovná plocha\Mathematics článok\simulation_output"

PRODUCTS_FILE    = os.path.join(EXCEL_DIR, "01_Products_anon.xlsx")
MACHINES_FILE    = os.path.join(EXCEL_DIR, "02_Machines_anon.xlsx")
ROUTING_FILE     = os.path.join(EXCEL_DIR, "04_Routing_anon.xlsx")
BOM_FILE         = os.path.join(EXCEL_DIR, "05_BOM_anon.xlsx")
OP_MACHINES_FILE = os.path.join(EXCEL_DIR, "06_OperationMachines_anon.xlsx")
CHANGEOVERS_FILE = os.path.join(EXCEL_DIR, "07_Changeovers_anon.xlsx")

N_REPLICATIONS = 15

RULES = ["SPT", "LPT", "FIFO", "RANDOM", "LRPT"]

sys.path.insert(0, PIPELINE_DIR)
try:
    from fjsp_des_pipeline import parse_industrial_excel, FJSPSimulator
except ImportError:
    print("ERROR: fjsp_des_pipeline.py not found.")
    print(f"       Set PIPELINE_DIR to the correct path (now: '{PIPELINE_DIR}')")
    sys.exit(1)

print("Parsing industrial Excel files...")
t0 = time.perf_counter()
instance = parse_industrial_excel(
    products_path    = PRODUCTS_FILE,
    machines_path    = MACHINES_FILE,
    routing_path     = ROUTING_FILE,
    bom_path         = BOM_FILE,
    op_machines_path = OP_MACHINES_FILE,
    changeovers_path = CHANGEOVERS_FILE,
    n_sample         = 252,
)
parse_time = time.perf_counter() - t0
print(f"  Parsed: {len(instance.jobs)} jobs, {len(instance.machines)} machines")
print(f"  Parse time: {parse_time:.2f}s\n")

print("=" * 60)
print("SINGLE REPLICATION TIMING (per rule)")
print("=" * 60)

single_times = {}
for rule in RULES:
    sim = FJSPSimulator(instance, schedule_rule=rule, seed=42, stochastic=True, cv=0.1)
    t_start    = time.perf_counter()
    kpis       = sim.run()
    elapsed_ms = (time.perf_counter() - t_start) * 1000
    single_times[rule] = elapsed_ms
    print(f"  {rule:6s}  {elapsed_ms:8.1f} ms   makespan={kpis.get('makespan', -1):.1f} min")

mean_single = statistics.mean(single_times.values())
print(f"\n  Mean single-replication time: {mean_single:.1f} ms")

print("\n" + "=" * 60)
print(f"MULTI-REPLICATION TIMING (n={N_REPLICATIONS} replications, FIFO)")
print("=" * 60)

rep_times = []
for rep in range(N_REPLICATIONS):
    sim = FJSPSimulator(instance, schedule_rule="FIFO", seed=rep, stochastic=True, cv=0.1)
    t_start    = time.perf_counter()
    kpis       = sim.run()
    elapsed_ms = (time.perf_counter() - t_start) * 1000
    rep_times.append(elapsed_ms)
    print(f"  Rep {rep+1:2d}/{N_REPLICATIONS}:  {elapsed_ms:8.1f} ms   makespan={kpis.get('makespan',-1):.1f} min")

mean_rep   = statistics.mean(rep_times)
stdev_rep  = statistics.stdev(rep_times)
total_5r   = mean_single * 5
total_15r  = mean_single * N_REPLICATIONS
total_full = mean_single * 5 * N_REPLICATIONS

print(f"\n  Mean per replication: {mean_rep:.1f} ± {stdev_rep:.1f} ms")
print(f"  Total (5 rules × 1 rep):  {total_5r/1000:.2f} s")
print(f"  Total (1 rule × {N_REPLICATIONS} reps): {total_15r/1000:.2f} s")
print(f"  Total (5 rules × {N_REPLICATIONS} reps): {total_full/1000:.2f} s  ({total_full/60000:.1f} min)")

GNN_INFERENCE_MS = 0.17

print("\n" + "=" * 60)
print("PROJECTED SPEEDUP vs. PolicyHGT (0.17 ms/sample)")
print("=" * 60)

configs = [
    ("Single replication, 1 rule",          mean_single * 1,                GNN_INFERENCE_MS * 1),
    ("Single replication, 5 rules",         mean_single * 5,                GNN_INFERENCE_MS * 5),
    (f"{N_REPLICATIONS} reps, 1 rule",      mean_rep * N_REPLICATIONS,      GNN_INFERENCE_MS * 1),
    (f"{N_REPLICATIONS} reps, 5 rules",     mean_rep * N_REPLICATIONS * 5,  GNN_INFERENCE_MS * 5),
]

for label, des_ms, gnn_ms in configs:
    speedup = des_ms / gnn_ms
    print(f"  {label:<35s}: DES={des_ms:9.1f}ms  GNN={gnn_ms:.2f}ms  Speedup={speedup:>10,.0f}×")

print("\n" + "=" * 60)
print("COPY-PASTE FOR PAPER (Table 7 replacement values)")
print("=" * 60)
print(f"  Industrial single replication (measured): {mean_single:.0f} ms = {mean_single/1000:.2f} s")
print(f"  Industrial × {N_REPLICATIONS} reps (measured): {mean_rep*N_REPLICATIONS:.0f} ms = {mean_rep*N_REPLICATIONS/1000:.1f} s")
speedup_mc   = (mean_single * N_REPLICATIONS) / (GNN_INFERENCE_MS * 1)
print(f"  Speedup ({N_REPLICATIONS} reps, 1 rule): {speedup_mc:,.0f}×")
speedup_full = (mean_single * 5 * N_REPLICATIONS) / (GNN_INFERENCE_MS * 5)
print(f"  Speedup ({N_REPLICATIONS} reps, 5 rules): {speedup_full:,.0f}×")
print()
print("Paste these into Tab. 7 in place of 'extrapolated' values.")
