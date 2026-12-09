#!/usr/bin/env python3
"""Run selected paper table conditions from the prepared command plans."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--dataset', action='append')
    parser.add_argument('--condition', action='append', choices=['base','random','detected','blank'])
    parser.add_argument('--model-paths', type=Path, required=True)
    parser.add_argument('--image-roots', type=Path, help='JSON mapping dataset keys to prepared image directories')
    parser.add_argument('--out-root', type=Path, default=ROOT/'outputs/main_table')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, help='Explicit override, recorded in the command log')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plans = json.loads((ROOT/'configs/main_table_runs.json').read_text(encoding='utf-8'))['jobs']
    paths = json.loads(args.model_paths.read_text(encoding='utf-8'))
    image_roots = json.loads(args.image_roots.read_text(encoding='utf-8')) if args.image_roots else {}
    known_models = {p['model'] for p in plans}
    known_datasets = {p['dataset'] for p in plans}
    if set(args.model)-known_models: parser.error('Unknown model key')
    if set(args.dataset or [])-known_datasets: parser.error('Unknown dataset key')
    selected = [p for p in plans if p['model'] in args.model and (not args.dataset or p['dataset'] in args.dataset) and (not args.condition or p['condition'] in args.condition)]
    if not selected: parser.error('No matching experiment plans')
    out_root = args.out_root.expanduser().resolve()
    for plan in selected:
        model_path = Path(paths[plan['model']]).expanduser().resolve()
        output = out_root/plan['model']/'eval'/plan['dataset']/f"{plan['condition']}.json"
        replacements = {'{model_path}':str(model_path),'{device}':args.device,'{output_json}':str(output)}
        command = [sys.executable]+[replacements.get(arg,arg) for arg in plan['argv']]
        flag_index = command.index('--textvqa_config')+1
        config_path = ROOT/command[flag_index]
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if plan['dataset'] in image_roots:
            image_root = Path(image_roots[plan['dataset']]).expanduser().resolve()
            for row in config['probes']:
                row['image_path'] = str(image_root/Path(row['image_path']).name)
            config_path = out_root/'configs'/f"{plan['model']}_{plan['dataset']}.json"
            config_path.parent.mkdir(parents=True,exist_ok=True)
            config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        command[flag_index] = str(config_path)
        if args.max_new_tokens is not None:
            command[command.index('--max_new_tokens')+1] = str(args.max_new_tokens)
        print(shlex.join(command),flush=True)
        if args.dry_run: continue
        if not model_path.is_dir(): raise FileNotFoundError(model_path)
        missing = [r['image_path'] for r in config['probes'] if not Path(r['image_path']).is_file()]
        if missing: raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[0]}")
        output.parent.mkdir(parents=True,exist_ok=True)
        log = output.with_suffix('.log')
        with log.open('w',encoding='utf-8') as stream:
            stream.write(json.dumps({'command_source':plan['command_source'],'command':command},ensure_ascii=False)+'\n')
            stream.flush()
            subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__ == '__main__':
    main()
