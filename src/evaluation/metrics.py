"""Retrieval metrics against independent, inclusive source-line evidence spans."""
def relevant(chunk, evidence):
    return any(chunk.file_path == e['file_path'] and
               chunk.start_line <= e['start_line'] <= e['end_line'] <= chunk.end_line
               for e in evidence)


def score(ranked, evidence, ks=(1, 3, 5, 10)):
    ranks = [i for i, c in enumerate(ranked, 1) if relevant(c, evidence)]
    return {**{f'hit@{k}': int(any(r <= k for r in ranks)) for k in ks},
            'mrr@10': 1 / ranks[0] if ranks and ranks[0] <= 10 else 0}


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['variant'], []).append(row)
    return {name: {key: sum(r['metrics'][key] for r in group) / len(group)
                   for key in group[0]['metrics']} for name, group in groups.items()}
