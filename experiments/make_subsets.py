"""Build the reduced-scale query sets and the lists of videos to download.

  wikihow_sub150.json      150 WikiHowQA test queries, random.sample with seed 0
  wikihow_train384.json    the other 384 WikiHowQA queries; only used to train the frame
                           selectors (experiments/fs/), never for evaluation
  videos_synthetic.txt     Synthetic QA corpus: every video of every query (178)
  videos_wikihow.txt       WikiHowQA corpus: first 3 related HowTo100M videos of each test
                           query (videos[0] is the gold one, the others are hard distractors)
  videos_all.txt           videos_synthetic.txt + videos_wikihow.txt (download list)
  videos_wikihow_train.txt gold videos of the training queries not already in videos_all.txt

Run from the repo root (any env with Python 3):
  python experiments/make_subsets.py
"""
import argparse
import ast
import json
import os
import random

N_QUERIES, TOP_K = 150, 3


def videos(sample):
    v = sample['videos']
    return ast.literal_eval(v) if isinstance(v, str) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='experiments/data')
    out = ap.parse_args().out_dir
    os.makedirs(out, exist_ok=True)

    wiki = json.load(open('datasets/qa/wikihow.json'))
    syn = json.load(open('datasets/qa/synthetic.json'))

    random.seed(0)
    sub = random.sample(wiki, N_QUERIES)
    json.dump(sub, open(f'{out}/wikihow_sub150.json', 'w'), indent=2)

    wiki_vids = sorted({v['video_id'] for x in sub for v in videos(x)[:TOP_K]})
    syn_vids = sorted({v['video_id'] for x in syn for v in videos(x)})
    open(f'{out}/videos_wikihow.txt', 'w').write('\n'.join(wiki_vids) + '\n')
    open(f'{out}/videos_synthetic.txt', 'w').write('\n'.join(syn_vids) + '\n')
    open(f'{out}/videos_all.txt', 'w').write('\n'.join(syn_vids + wiki_vids) + '\n')
    print('wikihow test queries', len(sub), 'videos', len(wiki_vids))
    print('synthetic videos', len(syn_vids), 'overlap', len(set(wiki_vids) & set(syn_vids)))

    # Training queries for the frame selectors: every WikiHowQA query outside the test subset.
    test_ids = {x['qid'] for x in sub}
    train = [dict(x, videos=videos(x)) for x in wiki if x['qid'] not in test_ids]
    json.dump(train, open(f'{out}/wikihow_train384.json', 'w'))
    have = set(syn_vids) | set(wiki_vids)
    train_vids = sorted({x['videos'][0]['video_id'] for x in train} - have)
    open(f'{out}/videos_wikihow_train.txt', 'w').write('\n'.join(train_vids) + '\n')
    print('wikihow train queries', len(train), 'extra gold videos', len(train_vids))


if __name__ == '__main__':
    main()
