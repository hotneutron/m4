#!/usr/bin/env python3
"""
ByteSim to M4 Training Data Converter

Converts ByteSim simulation output to M4 training format.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Convert ByteSim output to M4 training format')
    parser.add_argument('--fct_log', required=True, help='Path to ByteSim FCT log file')
    parser.add_argument('--topology', required=True, help='Path to ByteSim topology JSON file')
    parser.add_argument('--output_dir', required=True, help='Output directory for M4 training data')
    parser.add_argument('--msg_size', type=int, default=100000, help='Message size in bytes')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    return parser.parse_args()


def parse_fct_log(fct_log_path, verbose=False):
    flows = []
    with open(fct_log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                flow = {
                    'src_nic': int(parts[0]),
                    'dst_nic': int(parts[1]),
                    'src_qpn': int(parts[2]),
                    'dst_qpn': int(parts[3]),
                    'start_time': int(parts[4]),
                    'finish_time': int(parts[5]),
                    'fct': int(parts[6])
                }
                flows.append(flow)
            except ValueError:
                continue
    return flows


def parse_topology(topo_json_path, verbose=False):
    with open(topo_json_path, 'r') as f:
        topo = json.load(f)
    
    links = []
    nodes = set()
    
    for link in topo['topo']['links']:
        a_node = link['a_node']
        z_node = link['z_node']
        bandwidth = link['bandwidth']
        latency = link['latency']
        
        links.append({
            'src': a_node,
            'dst': z_node,
            'bandwidth_gbps': bandwidth,
            'bandwidth_bps': bandwidth * 1e9,
            'latency_ns': latency
        })
        nodes.add(a_node)
        nodes.add(z_node)
    
    reverse_links = []
    for link in links:
        reverse_links.append({
            'src': link['dst'],
            'dst': link['src'],
            'bandwidth_gbps': link['bandwidth_gbps'],
            'bandwidth_bps': link['bandwidth_bps'],
            'latency_ns': link['latency_ns']
        })
    
    all_links = links + reverse_links
    nodes = sorted(list(nodes))
    node_to_id = {node: i for i, node in enumerate(nodes)}
    
    return all_links, nodes, node_to_id


def build_m4_topology(links, nodes, node_to_id, output_path, verbose=False):
    switches = [n for n in nodes if 'GS' in n]
    gpus_per_host = 8
    
    with open(output_path, 'w') as f:
        f.write(f"{len(nodes)} {gpus_per_host} 0 {len(switches)} {len(links)} A100\n")
        switch_ids = [str(node_to_id[s]) for s in switches]
        f.write(' '.join(switch_ids) + '\n')
        for link in links:
            src_id = node_to_id[link['src']]
            dst_id = node_to_id[link['dst']]
            bandwidth = int(link['bandwidth_bps'])
            latency = link['latency_ns']
            f.write(f"{src_id} {dst_id} {bandwidth} {latency} 0\n")
    
    if verbose:
        print(f"  Written topology: {len(nodes)} nodes, {len(links)} links")


def compute_ideal_fct(size_bytes, bottleneck_bw_bps, total_latency_ns):
    transmission_time_s = size_bytes / (bottleneck_bw_bps / 8)
    transmission_time_ns = transmission_time_s * 1e9
    return int(transmission_time_ns + total_latency_ns)


def compute_flow_paths(flows, links, nodes, node_to_id, verbose=False):
    adj = defaultdict(list)
    for i, link in enumerate(links):
        adj[link['src']].append((link['dst'], i))
    
    def bfs_path(src_node, dst_node):
        if src_node == dst_node:
            return []
        visited = set()
        queue = [(src_node, [])]
        while queue:
            current, path = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            if current == dst_node:
                return path
            for next_node, link_idx in adj.get(current, []):
                if next_node not in visited:
                    queue.append((next_node, path + [link_idx]))
        return []
    
    flow_paths = []
    host_nodes = [n for n in nodes if 'host' in n.lower()]
    
    for flow in flows:
        src_host_idx = flow['src_nic'] // 8
        dst_host_idx = flow['dst_nic'] // 8
        
        if src_host_idx >= len(host_nodes) or dst_host_idx >= len(host_nodes):
            flow_paths.append([])
            continue
        
        src_node = host_nodes[src_host_idx]
        dst_node = host_nodes[dst_host_idx]
        path = bfs_path(src_node, dst_node)
        flow_paths.append(path)
    
    return flow_paths


def segment_busy_periods(flows, threshold_ns=100000000, verbose=False):
    if not flows:
        return []
    
    sorted_flows = sorted(enumerate(flows), key=lambda x: x[1]['start_time'])
    
    periods = []
    current_period = []
    period_end = 0
    period_start = 0
    
    for flow_id, flow in sorted_flows:
        if flow['start_time'] > period_end:
            if current_period:
                periods.append((current_period, period_start, period_end))
            current_period = [flow_id]
            period_start = flow['start_time']
            period_end = flow['finish_time']
        else:
            current_period.append(flow_id)
            period_end = max(period_end, flow['finish_time'])
    
    if current_period:
        periods.append((current_period, period_start, period_end))
    
    return periods


def convert_bytesim_to_m4(args):
    verbose = args.verbose
    
    print("=" * 50)
    print("ByteSim to M4 Converter")
    print("=" * 50)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n[1/5] Parsing FCT log: {args.fct_log}")
    flows = parse_fct_log(args.fct_log, verbose)
    print(f"  Parsed {len(flows)} flows")
    
    if not flows:
        print("ERROR: No flows found!")
        sys.exit(1)
    
    print(f"\n[2/5] Parsing topology: {args.topology}")
    links, nodes, node_to_id = parse_topology(args.topology, verbose)
    
    print(f"\n[3/5] Building M4 topology")
    build_m4_topology(links, nodes, node_to_id, os.path.join(args.output_dir, 'topology.txt'), verbose)
    
    print(f"\n[4/5] Converting flow data")
    
    flows_sorted = sorted(flows, key=lambda f: f['start_time'])
    
    fid = np.array([i for i in range(len(flows_sorted))], dtype=np.int32)
    fsize = np.array([args.msg_size] * len(flows_sorted), dtype=np.int64)
    fat = np.array([f['start_time'] for f in flows_sorted], dtype=np.int64)
    fct = np.array([f['fct'] for f in flows_sorted], dtype=np.int64)
    
    bottleneck_bw = 400e9
    base_latency = 1000
    fct_i = np.array([compute_ideal_fct(s, bottleneck_bw, base_latency) for s in fsize], dtype=np.int64)
    
    print("  Computing flow paths...")
    flow_paths = compute_flow_paths(flows_sorted, links, nodes, node_to_id, verbose)
    
    flink = np.array([f"{i}" for i in range(len(links))], dtype='<U16')
    
    flow_to_path = np.empty(len(flows_sorted), dtype=object)
    for i, path in enumerate(flow_paths):
        link_ids = [str(link_idx) for link_idx in path]
        flow_to_path[i] = link_ids
    
    print("  Segmenting busy periods...")
    periods = segment_busy_periods(flows_sorted, verbose=verbose)
    
    print(f"\n[5/5] Saving M4 training files")
    
    np.save(os.path.join(args.output_dir, 'fid.npy'), fid)
    np.save(os.path.join(args.output_dir, 'fsize.npy'), fsize)
    np.save(os.path.join(args.output_dir, 'fat.npy'), fat)
    np.save(os.path.join(args.output_dir, 'fct.npy'), fct)
    np.save(os.path.join(args.output_dir, 'fct_i.npy'), fct_i)
    np.save(os.path.join(args.output_dir, 'flink.npy'), flink)
    np.save(os.path.join(args.output_dir, 'flow_to_path.npy'), flow_to_path, allow_pickle=True)
    
    period_ids = [np.array(p[0], dtype=np.int32) for p in periods]
    period_times = np.array([[p[1], p[2]] for p in periods], dtype=np.int64)
    np.save(os.path.join(args.output_dir, 'period_t100000000.npy'), period_ids, allow_pickle=True)
    np.save(os.path.join(args.output_dir, 'period_time_t100000000.npy'), period_times)
    
    with open(os.path.join(args.output_dir, 'flows.txt'), 'w') as f:
        f.write(f"{len(flows_sorted)}\n")
        for i, flow in enumerate(flows_sorted):
            f.write(f"{i} {flow['src_nic']} {flow['src_nic']} {flow['dst_nic']} 3 100 {args.msg_size} {flow['start_time']}\n")
    
    print(f"  Saved {len(flows_sorted)} flows")
    
    print("\n" + "=" * 50)
    print("Conversion Summary")
    print("=" * 50)
    print(f"  Flows:          {len(flows_sorted)}")
    print(f"  Nodes:          {len(nodes)}")
    print(f"  Links:          {len(links)}")
    print(f"  Busy periods:   {len(periods)}")
    print(f"  FCT range:      {fct.min()/1e3:.3f}us - {fct.max()/1e3:.3f}us")
    print(f"\nOutput: {args.output_dir}")
    print("=" * 50)


if __name__ == '__main__':
    args = parse_args()
    convert_bytesim_to_m4(args)
