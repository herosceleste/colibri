"""Compile a local MycNA predictor into bounded next-layer read hints.

Only training imports NumPy and the separately installed NESM package.
Plans contain integer expert IDs, never Python objects or filenames.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math

ENGINES = {"glm": "glm_moe_dsa", "kimi": "kimi_k3", "qwen36": "qwen36",
           "qwen38": "qwen38", "glm53": "glm53", "inkling": "inkling",
           "olmoe": "olmoe", "mimo": "mimo",
           "deepseek_v4": "deepseek_v4", "deepseek_v41": "deepseek_v41"}


def geometry(args):
    family, layers, experts = args.engine, args.layers, args.experts
    if args.model and not (family and layers is not None and experts is not None):
        from family_registry import resolve_model
        model = resolve_model(args.model)
        family = family or model.descriptor.id
        config = model.config.get("text_config") or model.config
        if layers is None:
            layers = config.get("num_hidden_layers")
        if experts is None:
            experts = (config.get("num_experts") or config.get("n_routed_experts")
                       or config.get("num_local_experts"))
    if family not in ENGINES or not isinstance(layers, int) or not isinstance(experts, int):
        raise ValueError("use a supported MoE --model directory or supply --engine, --layers and --experts")
    if not 2 <= layers <= 256 or not 1 <= experts <= 1024:
        raise ValueError("requires 2..256 layers and 1..1024 routed experts")
    return ENGINES[family], layers, experts


def routes(path, layers, experts):
    """Keep row 0 only for single-row calls. Do not mix rows of batched prompts."""
    pending = None
    with path.open(encoding="ascii") as f:
        for line_no, line in enumerate(f, 1):
            try:
                fields = line.split()
                call, row, layer = map(int, fields[:3])
                if min(call, row, layer) < 0 or layer > layers or not 4 <= len(fields) <= 259:
                    raise ValueError
                ids = []
                for item in fields[3:]:
                    raw, gate = item.split(":")
                    expert = int(raw)
                    if not 0 <= expert < experts or not math.isfinite(float(gate)):
                        raise ValueError
                    ids.append(expert)
            except ValueError:
                raise ValueError(f"invalid route or incompatible geometry at line {line_no}") from None
            if row:
                pending = None
                yield None
            else:
                if pending is not None:
                    yield pending
                pending = (call, layer, tuple(ids))
    if pending is not None:
        yield pending


def memory(path, layers, experts):
    """A transition conditions on the first selected ID, never on future gates."""
    pairs, counts, previous = [], Counter(), None
    for route in routes(path, layers, experts):
        if route is not None:
            call, layer, ids = route
            if layer < layers:
                counts.update((layer, e) for e in ids)
                if previous and previous[0] + 1 == call and previous[1] + 1 == layer:
                    if len(pairs) == 1_000_000:
                        raise ValueError("use a shorter trace (at most one million transitions)")
                    pairs.append(((layer - 1, previous[2][0]), ids))
        previous = route
    if len(pairs) < 5:
        raise ValueError("need at least five adjacent single-row layer transitions; collect a longer decode")
    return pairs, counts


def rank(counter, limit):
    return sorted(counter, key=lambda e: (-counter[e], e))[:limit]


def fit_mycna(train, keys, vocab, budget, steps, seed):
    try:
        import numpy as np
        from nesm_mycna.mpo.model import MPOConfig, MycNA
        from nesm_mycna.learning.train import Adam
    except ImportError as exc:
        raise ValueError("MycNA requires NumPy and the local nesm-mycna 0.2 package. "
                         "See docs/nesm.md or choose --predictor transition.") from exc

    # Encode the layer and both bytes of the source ID. Each destination
    # layer has its own output vocabulary of up to 256 training IDs.
    def encode(batch):
        return np.array([[layer, src >> 8, src & 255] for layer, src in batch], dtype=np.int64)

    labels = {layer: {e: i for i, e in enumerate(ids)} for layer, ids in vocab.items()}
    # Sample uniformly over individual selected IDs without expanding the
    # whole trace into top-k training examples in RAM.
    ends, total = [], 0
    for key, ids in train:
        total += sum(e in labels[key[0]] for e in ids)
        ends.append(total)

    def example(index):
        pos = bisect_right(ends, index)
        key, ids = train[pos]
        valid = [labels[key[0]][e] for e in ids if e in labels[key[0]]]
        start = ends[pos - 1] if pos else 0
        return key, valid[index - start]

    rng = np.random.default_rng(seed)
    model = MycNA(MPOConfig(variant="B", n_cells=8, d=8, k_candidates=4, k_active=2,
                            slow_memory=True, seed=seed))
    opt = Adam({k: v for k, v in model.params.items() if k not in model.frozen}, lr=0.003)
    for _ in range(steps):
        batch = [example(int(i)) for i in rng.integers(total, size=16)]
        x = encode(key for key, _ in batch)
        y = np.zeros_like(x)
        y[:, -1] = [label for _, label in batch]
        loss, _, _ = model.forward(x, y, loss_start=2)
        if not math.isfinite(float(loss.value)):
            raise ValueError("nonfinite MycNA training loss")
        loss.backward()
        opt.step()
    table = {}
    for start in range(0, len(keys), 64):
        group = keys[start:start + 64]
        _, logits, _ = model.forward(encode(group))
        scores = logits[-1].value
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite MycNA scores")
        for key, row in zip(group, scores):
            ids = vocab[key[0]]
            order = np.argsort(-row[:len(ids)], kind="stable")[:budget]
            table[key] = [ids[i] for i in order]
    return table


def score(table, test):
    hits = issued = covered = 0
    for key, ids in test:
        guesses = table.get(key, ())
        covered += bool(guesses)
        issued += len(guesses)
        hits += sum(e in ids for e in guesses)
    return dict(selected=hits, hints=issued, covered=covered, transitions=len(test),
                precision=hits / issued if issued else None, hits_per_transition=hits / len(test))


def compile_tables(pairs, predictor, budget, steps, seed):
    # Freeze all three tables before scoring the chronological holdout.
    split = len(pairs) * 4 // 5
    train, test = pairs[:split], pairs[split:]
    by_layer, by_source = defaultdict(Counter), defaultdict(Counter)
    for key, target in train:
        by_layer[key[0]].update(target)
        by_source[key].update(target)
    vocab = {layer: rank(c, 256) for layer, c in by_layer.items()}
    keys = sorted(by_source)
    tables = {"frequency": {k: vocab[k[0]][:budget] for k in keys},
              "transition": {k: rank(by_source[k], budget) for k in keys}}
    if predictor == "mycna":
        tables["mycna"] = fit_mycna(train, keys, vocab, budget, steps, seed)
    return tables[predictor], {name: score(table, test) for name, table in tables.items()}


def history_text(engine, layers, experts, counts):
    # route_trace.h's stable FNV-1a engine identifier.
    tag = 2166136261
    for byte in engine.encode("ascii"):
        tag = ((tag ^ byte) * 16777619) & 0xffffffff
    return (f"-1 {layers} {experts}\n-2 1 {tag}\n" +
            "".join(f"{layer} {e} {n}\n" for (layer, e), n in sorted(counts.items())))


def run(args):
    try:
        engine, layers, experts = geometry(args)
        if args.steps < 1 or args.seed < 0:
            raise ValueError("steps must be positive and seed nonnegative")
        if args.out.exists():
            raise ValueError("output already exists, choose a new directory")
        pairs, counts = memory(args.trace, layers, experts)
        table, scores = compile_tables(pairs, args.predictor, args.budget, args.steps, args.seed)
        report = dict(engine=engine, layers=layers, experts=experts, budget=args.budget,
                      predictor=args.predictor, seed=args.seed, steps=args.steps if args.predictor == "mycna" else 0,
                      transitions=len(pairs), rows=len(table), scores=scores)
        args.out.mkdir(mode=0o700, parents=True)
        with (args.out / "nesm.plan").open("x", encoding="ascii", newline="\n") as f:
            print("NESM1", engine, layers, experts, args.budget, len(table), file=f)
            for (layer, src), ids in table.items():
                print(layer, src, len(ids), *ids, file=f)
        (args.out / "nesm.start").write_text(history_text(engine, layers, experts, counts), encoding="ascii")
        result = json.dumps(report, indent=2, allow_nan=False)
        (args.out / "nesm.json").write_text(result + "\n", encoding="ascii")
        print(result)
    except (OSError, ValueError) as error:
        raise SystemExit(f"nesm: {error}") from error
