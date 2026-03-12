#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import time
import random
import pickle
import warnings
import itertools
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import simpy

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)


@dataclass
class Operation:
    op_id:       str
    job_id:      str
    sequence:    int
    machines:    List[int]
    proc_times:  Dict[int, float]
    setup_time:  float = 5.0
    teardown:    float = 0.0


@dataclass
class Job:
    job_id:      str
    operations:  List[Operation]
    arrival:     float = 0.0
    due_date:    float = float('inf')
    priority:    int   = 1


@dataclass
class Machine:
    machine_id:  str
    workcenter:  str
    capacity:    int   = 1
    oee:         float = 0.85
    mtbf:        float = 100.0
    mttr:        float = 4.0
    avail_hours: float = 14.0


@dataclass
class JobShopInstance:
    name:     str
    jobs:     List[Job]
    machines: List[Machine]
    source:   str = "unknown"

    @property
    def n_jobs(self):     return len(self.jobs)
    @property
    def n_machines(self): return len(self.machines)
    @property
    def n_operations(self):
        return sum(len(j.operations) for j in self.jobs)


def parse_brandimarte(filepath: str) -> JobShopInstance:
    name = os.path.splitext(os.path.basename(filepath))[0]
    with open(filepath) as f:
        lines = [l.strip() for l in f if l.strip()]

    n_jobs, n_machines = map(int, lines[0].split())

    machines = [
        Machine(
            machine_id=f"M-{i+1:02d}",
            workcenter=f"WC-{(i % 5) + 1}",
            oee=np.random.uniform(0.80, 0.95),
            mtbf=np.random.uniform(80, 150),
            mttr=np.random.uniform(2, 8),
            avail_hours=np.random.uniform(10, 16),
        )
        for i in range(n_machines)
    ]

    jobs = []
    for j_idx, line in enumerate(lines[1:n_jobs+1]):
        tokens = list(map(int, line.split()))
        n_ops  = tokens[0]
        pos    = 1
        ops    = []
        for op_seq in range(n_ops):
            n_alt = tokens[pos]; pos += 1
            m_list, t_dict = [], {}
            for _ in range(n_alt):
                m_idx = tokens[pos]
                t     = float(tokens[pos+1])
                m_list.append(m_idx)
                t_dict[m_idx] = t
                pos += 2
            ops.append(Operation(
                op_id=f"J{j_idx+1}_O{op_seq+1}",
                job_id=f"J{j_idx+1}",
                sequence=op_seq+1,
                machines=m_list,
                proc_times=t_dict,
                setup_time=np.random.uniform(2, 8),
            ))
        jobs.append(Job(
            job_id=f"J{j_idx+1}",
            operations=ops,
            arrival=0.0,
            due_date=float('inf'),
            priority=random.randint(1, 3),
        ))

    return JobShopInstance(name=name, jobs=jobs, machines=machines,
                           source="brandimarte")


def parse_hurink(filepath: str, variant: str = "rdata") -> JobShopInstance:
    name = os.path.splitext(os.path.basename(filepath))[0]
    with open(filepath) as f:
        lines = [l.strip() for l in f if l.strip()]

    n_jobs, n_machines = map(int, lines[0].split())

    machines = [
        Machine(
            machine_id=f"M-{i+1:02d}",
            workcenter=f"WC-{(i % 5) + 1}",
            oee=np.random.uniform(0.80, 0.95),
            mtbf=np.random.uniform(80, 150),
            mttr=np.random.uniform(2, 8),
            avail_hours=np.random.uniform(10, 16),
        )
        for i in range(n_machines)
    ]

    jobs = []
    for j_idx, line in enumerate(lines[1:n_jobs+1]):
        tokens = list(map(int, line.split()))
        n_ops  = tokens[0]
        pos    = 1
        ops    = []
        for op_seq in range(n_ops):
            n_alt = tokens[pos]; pos += 1
            m_list, t_dict = [], {}
            for _ in range(n_alt):
                m_idx = tokens[pos]
                t     = float(tokens[pos+1])
                if 0 <= m_idx < n_machines:
                    m_list.append(m_idx)
                    t_dict[m_idx] = t
                pos += 2
            if not m_list:
                m_list = [0]; t_dict = {0: 10.0}
            ops.append(Operation(
                op_id=f"J{j_idx+1}_O{op_seq+1}",
                job_id=f"J{j_idx+1}",
                sequence=op_seq+1,
                machines=m_list,
                proc_times=t_dict,
                setup_time=np.random.uniform(2, 8),
            ))
        jobs.append(Job(
            job_id=f"J{j_idx+1}",
            operations=ops,
            arrival=0.0,
            due_date=float('inf'),
            priority=random.randint(1, 3),
        ))

    return JobShopInstance(name=name, jobs=jobs, machines=machines,
                           source=f"hurink_{variant}")


def parse_industrial_excel(
    products_path:    str,
    machines_path:    str,
    routing_path:     str,
    bom_path:         str,
    op_machines_path: str,
    changeovers_path: str,
    sample_skus:      Optional[List[str]] = None,
    n_sample:         int = 20,
) -> JobShopInstance:
    products    = pd.read_excel(products_path)
    machines_df = pd.read_excel(machines_path)
    routing_df  = pd.read_excel(routing_path)
    bom_df      = pd.read_excel(bom_path)
    op_mach_df  = pd.read_excel(op_machines_path)

    machine_ids = machines_df['Machine ID'].tolist()
    mach_idx    = {mid: i for i, mid in enumerate(machine_ids)}
    machines    = []
    for _, row in machines_df.iterrows():
        machines.append(Machine(
            machine_id  = row['Machine ID'],
            workcenter  = row['Workcenter ID'],
            oee         = float(row['OEE %']) / 100,
            mtbf        = float(row['MTBF Hours']),
            mttr        = float(row['MTTR Hours']),
            avail_hours = float(row['Available Hours/Day']),
        ))

    fg_skus = products[products['Type'] == 'FG']['SKU'].tolist()
    if sample_skus:
        selected = sample_skus
    else:
        sa_skus  = products[products['Type'] == 'SA']['SKU'].tolist()
        n_sa     = min(n_sample - len(fg_skus), len(sa_skus))
        selected = fg_skus + random.sample(sa_skus, n_sa)

    op_alt_machines = {}
    for _, row in op_mach_df.iterrows():
        oid = row['Operation ID']
        mid = row['Machine ID']
        if mid not in mach_idx:
            continue
        if oid not in op_alt_machines:
            op_alt_machines[oid] = {}
        op_alt_machines[oid][mach_idx[mid]] = None

    jobs = []
    for sku in selected:
        job_routing = routing_df[routing_df['Product SKU'] == sku].sort_values('Sequence')
        if job_routing.empty:
            continue
        ops = []
        for _, row in job_routing.iterrows():
            oid      = row['Operation ID']
            prim_mid = row['Primary Machine ID']
            run_time = float(row['Run Time/Unit (min)'])
            setup_t  = float(row['Setup Time (min)'])

            alt_df = op_mach_df[op_mach_df['Operation ID'] == oid]
            m_list, t_dict = [], {}
            for _, arow in alt_df.iterrows():
                mid = arow['Machine ID']
                if mid not in mach_idx:
                    continue
                idx        = mach_idx[mid]
                is_primary = bool(arow['Is Primary'])
                t          = run_time if is_primary else run_time * np.random.uniform(0.95, 1.15)
                m_list.append(idx)
                t_dict[idx] = round(t, 2)

            if not m_list and prim_mid in mach_idx:
                idx    = mach_idx[prim_mid]
                m_list = [idx]
                t_dict = {idx: run_time}

            if not m_list:
                continue

            ops.append(Operation(
                op_id      = oid,
                job_id     = sku,
                sequence   = int(row['Sequence']),
                machines   = m_list,
                proc_times = t_dict,
                setup_time = setup_t,
                teardown   = float(row['Teardown Time (min)']),
            ))

        if ops:
            jobs.append(Job(
                job_id     = sku,
                operations = ops,
                arrival    = 0.0,
                due_date   = float('inf'),
                priority   = random.randint(1, 3),
            ))

    return JobShopInstance(
        name     = f"industrial_n{len(jobs)}",
        jobs     = jobs,
        machines = machines,
        source   = "industrial",
    )


class FJSPSimulator:

    def __init__(
        self,
        instance:      JobShopInstance,
        schedule_rule: str   = 'SPT',
        warm_up:       float = 0.0,
        sim_time:      Optional[float] = None,
        seed:          int   = 42,
        stochastic:    bool  = True,
        cv:            float = 0.1,
    ):
        self.instance      = instance
        self.schedule_rule = schedule_rule.upper()
        self.warm_up       = warm_up
        self.stochastic    = stochastic
        self.cv            = cv
        self.seed          = seed
        random.seed(seed)
        np.random.seed(seed)

        if sim_time is None:
            total_work = sum(
                min(op.proc_times.values())
                for job in instance.jobs
                for op in job.operations
            )
            self.sim_time = max(total_work * 3, 1000.0)
        else:
            self.sim_time = sim_time

        self.completion_times: Dict[str, float] = {}
        self.start_times:      Dict[str, float] = {}
        self.machine_busy:     Dict[str, float] = {
            m.machine_id: 0.0 for m in instance.machines
        }
        self.queue_lengths:  Dict[str, List[float]] = {
            m.machine_id: [] for m in instance.machines
        }
        self.wip_snapshots: List[float] = []
        self.flow_times:    List[float] = []

    def _proc_time(self, nominal: float) -> float:
        if not self.stochastic or nominal == 0:
            return nominal
        sigma = np.sqrt(np.log(1 + self.cv**2))
        mu    = np.log(nominal) - sigma**2 / 2
        return max(0.01, np.random.lognormal(mu, sigma))

    def _select_machine(self, op: Operation, machine_resources: Dict) -> int:
        candidates = [
            (m_idx, machine_resources[m_idx])
            for m_idx in op.machines
            if m_idx in machine_resources
        ]
        if not candidates:
            return op.machines[0]

        rule = self.schedule_rule
        if rule == 'SPT':
            return min(candidates, key=lambda x: op.proc_times.get(x[0], 9999))[0]
        elif rule == 'LPT':
            return max(candidates, key=lambda x: op.proc_times.get(x[0], 0))[0]
        elif rule == 'FIFO':
            return min(candidates, key=lambda x: len(x[1].put_queue))[0]
        elif rule == 'RANDOM':
            return random.choice(candidates)[0]
        elif rule == 'LRPT':
            return min(candidates, key=lambda x: op.proc_times.get(x[0], 9999))[0]
        elif rule == 'MOR':
            return min(candidates, key=lambda x: op.proc_times.get(x[0], 9999))[0]
        else:
            return candidates[0][0]

    def _job_process(self, env: simpy.Environment, job: Job,
                     machine_resources: Dict, stats: Dict):
        yield env.timeout(job.arrival)
        job_start = env.now

        for op in job.operations:
            m_idx    = self._select_machine(op, machine_resources)
            resource = machine_resources[m_idx]
            m_id     = self.instance.machines[m_idx].machine_id

            self.queue_lengths[m_id].append(len(resource.queue))

            with resource.request() as req:
                yield req

                setup = self._proc_time(op.setup_time)
                yield env.timeout(setup)

                proc    = self._proc_time(op.proc_times[m_idx])
                t_start = env.now

                if env.now >= self.warm_up:
                    yield env.timeout(proc)
                    self.machine_busy[m_id] += proc
                else:
                    yield env.timeout(proc)

                if op.teardown > 0:
                    yield env.timeout(self._proc_time(op.teardown))

        if env.now >= self.warm_up:
            flow_t = env.now - max(job_start, self.warm_up)
            self.flow_times.append(flow_t)
            self.completion_times[job.job_id] = env.now

    def _wip_monitor(self, env: simpy.Environment, interval: float = 10.0):
        while True:
            wip = len(self.instance.jobs) - len(self.completion_times)
            self.wip_snapshots.append(max(0, wip))
            yield env.timeout(interval)

    def run(self) -> Dict[str, float]:
        env = simpy.Environment()

        machine_resources = {
            i: simpy.Resource(env, capacity=1)
            for i in range(self.instance.n_machines)
        }

        stats = {}

        for job in self.instance.jobs:
            env.process(self._job_process(env, job, machine_resources, stats))

        env.process(self._wip_monitor(env, interval=max(1.0, self.sim_time/200)))

        env.run(until=self.sim_time)

        return self._compute_kpis()

    def _compute_kpis(self) -> Dict[str, float]:
        n_completed = len(self.completion_times)
        n_jobs      = self.instance.n_jobs

        if self.completion_times:
            makespan = max(self.completion_times.values())
        else:
            makespan = self.sim_time

        throughput    = (n_completed / makespan * 60) if makespan > 0 else 0.0
        avg_flow_time = np.mean(self.flow_times) if self.flow_times else makespan

        n_mach      = self.instance.n_machines
        active_time = makespan - self.warm_up if makespan > self.warm_up else makespan
        if active_time > 0 and n_mach > 0:
            avg_util = np.mean([
                min(1.0, busy / active_time)
                for busy in self.machine_busy.values()
            ])
        else:
            avg_util = 0.0

        avg_wip   = np.mean(self.wip_snapshots) if self.wip_snapshots else n_jobs / 2
        all_queues = [q for qs in self.queue_lengths.values() for q in qs]
        avg_queue  = np.mean(all_queues) if all_queues else 0.0
        tardiness  = 0.0

        return {
            'makespan':        round(makespan, 3),
            'throughput':      round(throughput, 4),
            'avg_flow_time':   round(avg_flow_time, 3),
            'avg_utilization': round(float(avg_util), 4),
            'avg_wip':         round(float(avg_wip), 3),
            'avg_queue_len':   round(float(avg_queue), 3),
            'tardiness':       round(tardiness, 4),
            'n_completed':     n_completed,
            'n_jobs':          n_jobs,
            'completion_rate': round(n_completed / n_jobs, 4) if n_jobs > 0 else 0.0,
        }


def extract_graph_features(instance: JobShopInstance) -> Dict:
    machine_features = []
    machine_op_count = {i: 0 for i in range(instance.n_machines)}

    for job in instance.jobs:
        for op in job.operations:
            for m_idx in op.machines:
                machine_op_count[m_idx] += 1

    for i, m in enumerate(instance.machines):
        machine_features.append([
            m.oee,
            m.mtbf / 200.0,
            m.mttr / 10.0,
            m.avail_hours / 24.0,
            machine_op_count[i] / max(1, instance.n_operations),
            float(m.capacity),
        ])

    op_features  = []
    op_list      = []
    job_features = []

    for j_idx, job in enumerate(instance.jobs):
        n_ops = len(job.operations)
        for o_idx, op in enumerate(job.operations):
            times = list(op.proc_times.values())
            op_features.append([
                min(times),
                max(times),
                np.mean(times),
                op.setup_time,
                len(op.machines) / max(1, instance.n_machines),
                op.sequence / max(1, n_ops),
                op.teardown,
            ])
            op_list.append((j_idx, o_idx))

    max_arrival = max(j.arrival for j in instance.jobs) + 1e-6
    for job in instance.jobs:
        ops_times = [min(op.proc_times.values()) for op in job.operations]
        job_features.append([
            len(job.operations) / max(1, instance.n_operations),
            sum(ops_times),
            np.mean(ops_times),
            job.priority / 3.0,
            job.arrival / max_arrival,
        ])

    op_machine_src, op_machine_dst, op_machine_attr = [], [], []
    global_op_idx = 0
    for j_idx, job in enumerate(instance.jobs):
        for op in job.operations:
            for m_idx in op.machines:
                op_machine_src.append(global_op_idx)
                op_machine_dst.append(m_idx)
                op_machine_attr.append([
                    op.proc_times[m_idx],
                    op.setup_time,
                    float(m_idx == op.machines[0]),
                ])
            global_op_idx += 1

    prec_src, prec_dst = [], []
    global_op_idx = 0
    for job in instance.jobs:
        for o_idx in range(len(job.operations) - 1):
            prec_src.append(global_op_idx + o_idx)
            prec_dst.append(global_op_idx + o_idx + 1)
        global_op_idx += len(job.operations)

    job_op_src, job_op_dst = [], []
    global_op_idx = 0
    for j_idx, job in enumerate(instance.jobs):
        for _ in job.operations:
            job_op_src.append(j_idx)
            job_op_dst.append(global_op_idx)
            global_op_idx += 1

    return {
        'machine_x':             np.array(machine_features, dtype=np.float32),
        'operation_x':           np.array(op_features,      dtype=np.float32),
        'job_x':                 np.array(job_features,      dtype=np.float32),
        'op_machine_edge_index': (op_machine_src, op_machine_dst),
        'op_machine_edge_attr':  np.array(op_machine_attr,  dtype=np.float32),
        'prec_edge_index':       (prec_src, prec_dst),
        'job_op_edge_index':     (job_op_src, job_op_dst),
        'n_jobs':                instance.n_jobs,
        'n_machines':            instance.n_machines,
        'n_operations':          instance.n_operations,
        'instance_name':         instance.name,
        'source':                instance.source,
    }


DISPATCH_RULES = ['SPT', 'LPT', 'FIFO', 'RANDOM', 'LRPT']
KPI_KEYS = ['makespan', 'throughput', 'avg_flow_time',
            'avg_utilization', 'avg_wip', 'avg_queue_len']


def generate_dataset_from_instances(
    instances:  List[JobShopInstance],
    n_runs_per: int   = 10,
    stochastic: bool  = True,
    cv:         float = 0.1,
    verbose:    bool  = True,
) -> List[Dict]:
    dataset = []
    rules   = DISPATCH_RULES
    total   = len(instances) * len(rules) * n_runs_per
    done    = 0

    for inst in instances:
        graph_feat = extract_graph_features(inst)

        for rule in rules:
            for run_i in range(n_runs_per):
                seed = run_i * 1000 + hash(inst.name + rule) % 1000

                try:
                    sim = FJSPSimulator(
                        instance      = inst,
                        schedule_rule = rule,
                        stochastic    = stochastic,
                        cv            = cv,
                        seed          = seed,
                    )
                    t0   = time.time()
                    kpis = sim.run()
                    t_sim= time.time() - t0

                    dataset.append({
                        'graph': graph_feat,
                        'kpis':  {k: kpis[k] for k in KPI_KEYS},
                        'meta':  {
                            'instance':   inst.name,
                            'source':     inst.source,
                            'rule':       rule,
                            'run':        run_i,
                            'seed':       seed,
                            'sim_time_s': round(t_sim, 3),
                        }
                    })
                except Exception as e:
                    if verbose:
                        print(f"  ⚠ SKIP {inst.name}/{rule}/run{run_i}: {e}")

                done += 1
                if verbose and done % 50 == 0:
                    pct = done / total * 100
                    print(f"  [{done}/{total}] {pct:.0f}%  last: {inst.name} {rule}")

    return dataset


def generate_all(
    brandimarte_dir:   str,
    hurink_rdata_dir:  str,
    industrial_files:  Optional[Dict] = None,
    output_dir:        str = ".",
    n_runs_benchmark:  int = 15,
    n_runs_industrial: int = 20,
):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("DATASET 1: Brandimarte (mk01–mk15)")
    print("="*60)
    bm_files = sorted([
        os.path.join(brandimarte_dir, f)
        for f in os.listdir(brandimarte_dir)
        if f.endswith('.txt')
    ])
    bm_instances = [parse_brandimarte(f) for f in bm_files]
    print(f"  Loaded {len(bm_instances)} instances")
    for inst in bm_instances:
        print(f"    {inst.name}: {inst.n_jobs} jobs × {inst.n_machines} machines "
              f"× {inst.n_operations} ops")

    bm_dataset = generate_dataset_from_instances(
        bm_instances, n_runs_per=n_runs_benchmark, verbose=True
    )
    out_bm = os.path.join(output_dir, "dataset_brandimarte.pkl")
    with open(out_bm, 'wb') as f:
        pickle.dump(bm_dataset, f)
    print(f"  ✓ Saved {len(bm_dataset)} samples → {out_bm}")

    print("\n" + "="*60)
    print("DATASET 2: Hurink rdata (subset)")
    print("="*60)
    hurink_files = sorted([
        os.path.join(hurink_rdata_dir, f)
        for f in os.listdir(hurink_rdata_dir)
        if f.endswith('.txt')
    ])
    selected_hurink = [
        f for f in hurink_files
        if any(
            os.path.basename(f).startswith(p)
            for p in ['la0', 'la1', 'la2', 'abz', 'car']
        )
    ][:30]
    hurink_instances = [parse_hurink(f, 'rdata') for f in selected_hurink]
    print(f"  Loaded {len(hurink_instances)} instances")

    hurink_dataset = generate_dataset_from_instances(
        hurink_instances, n_runs_per=n_runs_benchmark, verbose=True
    )
    out_h = os.path.join(output_dir, "dataset_hurink.pkl")
    with open(out_h, 'wb') as f:
        pickle.dump(hurink_dataset, f)
    print(f"  ✓ Saved {len(hurink_dataset)} samples → {out_h}")

    if industrial_files:
        print("\n" + "="*60)
        print("DATASET 3: Industrial Case Study")
        print("="*60)

        ind_instances = []
        n_configs = 10
        for cfg_i in range(n_configs):
            random.seed(cfg_i * 7)
            inst = parse_industrial_excel(
                **industrial_files,
                n_sample=random.randint(10, 25),
            )
            inst.name = f"industrial_cfg{cfg_i+1}"
            ind_instances.append(inst)
            print(f"  Config {cfg_i+1}: {inst.n_jobs} jobs × "
                  f"{inst.n_machines} machines × {inst.n_operations} ops")

        ind_dataset = generate_dataset_from_instances(
            ind_instances, n_runs_per=n_runs_industrial, verbose=True
        )
        out_i = os.path.join(output_dir, "dataset_industrial.pkl")
        with open(out_i, 'wb') as f:
            pickle.dump(ind_dataset, f)
        print(f"  ✓ Saved {len(ind_dataset)} samples → {out_i}")

        all_data = bm_dataset + hurink_dataset + ind_dataset
    else:
        all_data = bm_dataset + hurink_dataset

    out_all = os.path.join(output_dir, "dataset_combined.pkl")
    with open(out_all, 'wb') as f:
        pickle.dump(all_data, f)
    print(f"\n✓ Combined dataset: {len(all_data)} total samples → {out_all}")

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    sources = {}
    for sample in all_data:
        src = sample['meta']['source']
        sources[src] = sources.get(src, 0) + 1
    for src, cnt in sources.items():
        print(f"  {src:20s}: {cnt:5d} samples")

    kpi_arr = np.array([[s['kpis'][k] for k in KPI_KEYS] for s in all_data])
    print("\nKPI statistics (all samples):")
    for i, k in enumerate(KPI_KEYS):
        col = kpi_arr[:, i]
        print(f"  {k:20s}: mean={col.mean():.3f}  std={col.std():.3f}  "
              f"min={col.min():.3f}  max={col.max():.3f}")

    return all_data


if __name__ == "__main__":

    BASE = os.path.dirname(os.path.abspath(__file__))

    BRANDIMARTE_DIR  = os.path.join(BASE, "brandimarte")
    HURINK_RDATA_DIR = os.path.join(BASE, "hurink", "rdata")
    OUTPUT_DIR       = os.path.join(BASE, "simulation_output")

    INDUSTRIAL_FILES = {
        "products_path":    os.path.join(BASE, "01_Products_anon.xlsx"),
        "machines_path":    os.path.join(BASE, "02_Machines_anon.xlsx"),
        "routing_path":     os.path.join(BASE, "04_Routing_anon.xlsx"),
        "bom_path":         os.path.join(BASE, "05_BOM_anon.xlsx"),
        "op_machines_path": os.path.join(BASE, "06_OperationMachines_anon.xlsx"),
        "changeovers_path": os.path.join(BASE, "07_Changeovers_anon.xlsx"),
    }

    print(f"Working directory: {BASE}")

    print("FJSP DES Pipeline — Dataset Generation")
    print("Estimated time: 20–60 min depending on hardware")
    print()

    t_start = time.time()

    dataset = generate_all(
        brandimarte_dir   = BRANDIMARTE_DIR,
        hurink_rdata_dir  = HURINK_RDATA_DIR,
        industrial_files  = INDUSTRIAL_FILES,
        output_dir        = OUTPUT_DIR,
        n_runs_benchmark  = 15,
        n_runs_industrial = 20,
    )

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed/60:.1f} min")
    print(f"Dataset ready in: {OUTPUT_DIR}/")
    print("Files to send back:")
    print("  → dataset_brandimarte.pkl")
    print("  → dataset_hurink.pkl")
    print("  → dataset_industrial.pkl")
    print("  → dataset_combined.pkl")
