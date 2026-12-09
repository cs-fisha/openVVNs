#!/usr/bin/env python3
"""Score paper conditions using the original task-specific metric scripts."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ['base','random','detected','blank']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',action='append',required=True)
    parser.add_argument('--dataset',action='append',required=True,choices=['textvqa','ocrbench','docvqa','chartqa','vqav2','gqa','mmbench'])
    args=parser.parse_args()
    for model in args.model:
        for dataset in args.dataset:
            eval_root=args.root.resolve()/model/'eval'/dataset
            score_root=args.root.resolve()/model/'score'/dataset
            score_root.mkdir(parents=True,exist_ok=True)
            if dataset=='textvqa':
                for group in GROUPS:
                    subprocess.run([sys.executable,str(ROOT/'repro/score_textvqa_outputs.py'),'--input_json',str(eval_root/f'{group}.json'),'--output_json',str(score_root/f'{group}.json')],check=True)
            else:
                script='summarize_original_vqa_official_strict.py' if dataset in ['ocrbench','docvqa','chartqa'] else 'summarize_newvqa_dataset_aware.py'
                command=[sys.executable,str(ROOT/'repro'/script)]
                if dataset in ['ocrbench','docvqa','chartqa']: command+=['--dataset',dataset]
                for group in GROUPS: command+=['--group',f'{group}={eval_root/group}.json']
                command+=['--output_json',str(score_root/'summary.json')]
                subprocess.run(command,check=True)


if __name__=='__main__':
    main()
