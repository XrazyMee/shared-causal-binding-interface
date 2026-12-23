from __future__ import annotations

import random
from typing import Any, Sequence

from src.data.vocab_filter import filter_shared_single_token_words

# ==============================================================================
# Globally Disjoint Anchor Pools (NEVER used in D1-D6)
# ==============================================================================
ANCHOR_COUNTRIES = [
    "Belgium", "Andorra", "Morocco", "Thailand", "Finland", "Iceland",
    "Hungary", "Romania", "Croatia", "Slovenia", "Estonia", "Latvia",
    "Lithuania", "Bulgaria", "Slovakia", "Uruguay", "Ecuador", "Bolivia",
    "Paraguay", "Tunisia", "Jordan", "Oman", "Nepal", "Bhutan",
    "Laos", "Cambodia", "Mongolia", "Senegal", "Ghana", "Zambia",
]
ANCHOR_CITIES = [
    "Antwerp", "Porto", "Rabat", "Bangkok", "Helsinki", "Reykjavik",
    "Budapest", "Bucharest", "Zagreb", "Ljubljana", "Tallinn", "Riga",
    "Vilnius", "Sofia", "Bratislava", "Montevideo", "Quito", "Sucre",
    "Asuncion", "Tunis", "Amman", "Muscat", "Kathmandu", "Thimphu",
    "Vientiane", "Ulaanbaatar", "Dakar", "Accra", "Lusaka", "Bruges",
]
ANCHOR_PEOPLE = [
    "Galileo", "Newton", "Euler", "Gauss", "Darwin", "Pasteur",
    "Curie", "Faraday", "Maxwell", "Planck", "Bohr", "Fermi",
    "Dirac", "Turing", "Lovelace", "Hilbert", "Noether", "Ramanujan",
    "Mendel", "Kepler", "Copernicus", "Archimedes", "Euclid", "Aristotle",
    "Plato", "Socrates", "Descartes", "Leibniz", "Laplace", "Lagrange",
]
ANCHOR_SPECIES = [
    "salmon", "trout", "herring", "sardine", "mackerel", "falcon",
    "sparrow", "pigeon", "swallow", "robin", "beetle", "cricket",
    "mantis", "dragonfly", "ladybug", "maple", "cedar", "birch",
    "willow", "spruce", "orchid", "tulip", "daisy", "clover",
    "fern", "lobster", "shrimp", "oyster", "clam", "mussel",
]
ANCHOR_OBJECTS = [
    "hammer", "chisel", "wrench", "pliers", "screwdriver", "kettle",
    "ladle", "skillet", "colander", "teapot", "lantern", "compass",
    "hourglass", "telescope", "microscope", "violin", "cello", "flute",
    "trumpet", "harp", "blanket", "pillow", "curtain", "carpet",
    "towel", "envelope", "notebook", "stapler", "eraser", "ruler",
]

ANCHOR_BIND_PEOPLE = [
    "Arthur", "Clara", "Edward", "Evelyn", "Frederick", "Gladys",
    "Harold", "Irene", "Jasper", "Mabel", "Norman", "Olive",
    "Percival", "Rosemary", "Stanley", "Theresa", "Vincent", "Beatrice",
    "Clarence", "Dorothy", "Ernest", "Gertrude", "Gilbert", "Harriet",
    "Leonard", "Mildred", "Oswald", "Priscilla", "Raymond", "Sylvia",
]
ANCHOR_BIND_PROFESSIONS = [
    "baker", "carpenter", "dentist", "engineer", "farmer", "gardener",
    "jeweler", "lawyer", "mechanic", "nurse", "painter", "plumber",
    "potter", "sailor", "tailor", "teacher", "welder", "architect",
    "botanist", "chemist", "florist", "grocer", "mason", "optician",
    "pharmacist", "pilot", "sculptor", "surgeon", "weaver", "butcher",
]

# ==============================================================================
# Evaluation Pools (Disjoint from all Anchor Pools)
# ==============================================================================
EVAL_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Emma", "Frank", "Grace", "Henry",
    "Jack", "Kate", "Liam", "Mia", "Noah", "Paul", "Sam", "Tina",
    "Victor", "Wendy", "Ben", "Dan", "Eva", "Leo", "Max", "Owen",
    "Rosa", "Tom", "Luke", "Anna", "Mark", "Jane",
]
EVAL_CITIES = [
    "Paris", "London", "Rome", "Berlin", "Madrid", "Tokyo", "Seoul",
    "Vienna", "Prague", "Dublin", "Lisbon", "Athens", "Oslo", "Bern",
    "Lyon", "Milan", "Venice", "Munich", "Zurich", "Boston",
    "Chicago", "Austin", "Seattle", "Denver", "Miami", "Cairo",
    "Lima", "Sydney", "Toronto", "Kyoto",
]
EVAL_OBJECTS = [
    "cup", "ball", "book", "box", "ring", "key", "hat", "bag",
    "pen", "coin", "card", "desk", "lamp", "bowl", "fork", "spoon",
    "plate", "shirt", "shoe", "coat", "clock", "phone", "glass", "chair",
    "table", "watch", "brush", "knife", "stone", "brick",
]
EVAL_COLORS = [
    "red", "blue", "green", "yellow", "black", "white", "gray",
    "brown", "pink", "purple", "orange", "silver", "gold",
]
EVAL_ANIMALS = [
    "cat", "dog", "lion", "tiger", "bear", "wolf", "fox", "deer",
    "horse", "sheep", "cow", "goat", "pig", "duck", "swan", "owl",
    "eagle", "hawk", "crow", "frog", "snake", "whale", "shark", "seal",
    "zebra", "camel", "panda", "koala", "monkey", "rabbit",
]
EVAL_COUNTRIES = [
    "France", "Spain", "Italy", "Germany", "Japan", "Korea", "China",
    "India", "Brazil", "Canada", "Mexico", "Egypt", "Greece", "Norway",
    "Sweden", "Poland", "Turkey", "Chile", "Peru", "Cuba", "Kenya",
    "Iran", "Iraq", "Mali", "Chad", "Fiji",
]
EVAL_HOBBIES = [
    "chess", "tennis", "golf", "skiing", "rowing", "diving", "hiking",
    "cycling", "cooking", "reading", "singing", "dancing", "coding",
    "drawing", "yoga", "boxing", "fencing", "sailing", "surfing", "fishing",
]
EVAL_MULTITOKEN_NAMES = [
    "Alexander Hamilton", "Napoleon Bonaparte", "Julius Caesar", "Marcus Aurelius",
    "Marco Polo", "Vasco da Gama", "Amelia Earhart", "Neil Armstrong",
    "Rosalind Franklin", "Katherine Johnson", "Salvador Dali", "Zaha Hadid",
    "Ansel Adams", "Roald Amundsen", "Jacques Cousteau",
]
EVAL_MULTITOKEN_PLACES = [
    "Buenos Aires", "San Francisco", "Los Angeles", "New Orleans",
    "Las Vegas", "Salt Lake City", "Kuala Lumpur", "Addis Ababa",
    "Cape Town", "Saint Petersburg", "Monte Carlo", "Santa Monica",
    "Baton Rouge", "San Diego", "Santa Fe",
]
EVAL_ZH_EN_NAMES = [
    ("张伟", "Wei"), ("李敏", "Min"), ("王强", "Qiang"), ("陈静", "Jing"),
    ("刘洋", "Yang"), ("赵磊", "Lei"), ("周杰", "Jie"), ("吴芳", "Fang"),
    ("黄涛", "Tao"), ("孙丽", "Li"), ("马超", "Chao"), ("朱琳", "Lin"),
]
EVAL_ZH_EN_CITIES = [
    ("巴黎", "Paris"), ("伦敦", "London"), ("东京", "Tokyo"), ("柏林", "Berlin"),
    ("罗马", "Rome"), ("马德里", "Madrid"), ("首尔", "Seoul"), ("维也纳", "Vienna"),
    ("悉尼", "Sydney"), ("开罗", "Cairo"), ("波士顿", "Boston"), ("京都", "Kyoto"),
]
EVAL_PROFESSIONS = [
    "doctor", "artist", "writer", "judge", "actor", "singer", "chef",
    "driver", "guard", "clerk", "coach", "guide", "miner", "monk",
    "poet", "queen", "king", "knight", "scout", "spy", "mayor",
    "dean", "priest", "chief", "host", "cook", "ranger", "banker",
    "trader", "tutor",
]
EVAL_CONTAINERS = [
    "crate", "trunk", "locker", "drawer", "basket",
    "cabinet", "suitcase", "folder", "pouch", "carton",
]
EVAL_ITEMS = [
    "jade", "opal", "topaz", "amber", "crystal", "marble", "feather",
    "ribbon", "button", "ticket", "stamp", "medal", "badge", "whistle",
    "magnet", "candle", "mirror", "shell",
]

NEUTRAL_FILLER_CLAUSES = [
    "after checking the morning weather forecast carefully",
    "while walking quietly past the old stone bridge near the park",
    "during a brief afternoon break before the scheduled meeting",
    "shortly after reading the local newspaper on the wooden bench",
    "before organizing the daily notes on the quiet corner desk",
    "under a clear autumn sky with gentle wind across the square",
    "between two routine errands along the tree-lined avenue",
    "while listening to the distant bell tower chime at noon",
    "after reviewing several routine letters from the regional office",
    "during an unhurried stroll beside the calm riverfront path",
    "following a lengthy discussion about seasonal train schedules and routes",
    "right before packing a small travel bag for the upcoming weekend trip",
]


def _append_span(
    parts: list[str],
    spans: list[dict[str, Any]],
    text: str,
    slot: int,
    role: str,
) -> None:
    start = sum(len(p) for p in parts)
    parts.append(text)
    end = start + len(text)
    spans.append({"text": text, "char_start": start, "char_end": end, "slot": slot, "role": role})


def build_anchor_sem(n: int = 3000, seed: int = 42) -> list[dict[str, Any]]:
    """Build Anchor-Sem: 3,000 neutral entity declarative statements across 5 semantic categories."""
    rng = random.Random(seed)
    category_pools = {
        "country": (
            ANCHOR_COUNTRIES,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            ANCHOR_CITIES,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            ANCHOR_PEOPLE,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes written by or about {e}.",
                "Biographers examine notebooks attributed to {e} with great care.",
                "Seminars often revisit foundational arguments associated with {e}.",
            ],
        ),
        "species": (
            ANCHOR_SPECIES,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            ANCHOR_OBJECTS,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    categories = list(category_pools.keys())
    records: list[dict[str, Any]] = []
    for idx in range(n):
        cat = categories[idx % len(categories)]
        pool, templates = category_pools[cat]
        entity = pool[(idx // len(categories) + rng.randrange(len(pool))) % len(pool)]
        tmpl = templates[rng.randrange(len(templates))]
        prefix, suffix = tmpl.split("{e}")
        parts: list[str] = []
        entity_spans: list[dict[str, Any]] = []
        parts.append(prefix)
        _append_span(parts, entity_spans, entity, slot=0, role="entity")
        parts.append(suffix)
        prompt = "".join(parts)
        records.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": prompt,
                "entity_spans": entity_spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": entity,
                "slot_answers": [entity],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_anchor_bind(n: int = 1000, seed: int = 42) -> list[dict[str, Any]]:
    """Build Anchor-Bind: 1,000 3-slot Person-Profession records (50% fixed, 50% variable length).

    Generated in cyclic-rotation triples so every entity appears across all 3 slots,
    enabling exact entity-paired binding differences Delta b(k -> j) = h(e, j) - h(e, k).
    """
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    idx = 0
    triple_id = 0
    while idx < n:
        people = rng.sample(ANCHOR_BIND_PEOPLE, 3)
        profs = rng.sample(ANCHOR_BIND_PROFESSIONS, 3)
        is_var = (triple_id % 2) == 1
        clauses = [rng.choice(NEUTRAL_FILLER_CLAUSES) if is_var else "" for _ in range(3)]
        for rot in range(3):
            if idx >= n:
                break
            rot_people = [people[(k + rot) % 3] for k in range(3)]
            rot_profs = [profs[(k + rot) % 3] for k in range(3)]
            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []
            for k in range(3):
                if k > 0:
                    parts.append(" ")
                if is_var and clauses[k]:
                    parts.append(f"{clauses[k].capitalize()}, ")
                _append_span(parts, entity_spans, rot_people[k], slot=k, role="entity")
                parts.append(" works as a ")
                _append_span(parts, attr_spans, rot_profs[k], slot=k, role="attr")
                parts.append(".")
            query_slot = idx % 3
            parts.append(
                f" Question: What is {rot_people[query_slot]}'s profession? "
                f"Answer: {rot_people[query_slot]} works as a"
            )
            records.append(
                {
                    "id": f"anchor_bind_{idx:05d}",
                    "prompt": "".join(parts),
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": rot_profs[query_slot],
                    "slot_answers": rot_profs,
                    "num_slots": 3,
                    "domain": "Person-Profession",
                    "split": "anchor",
                    "triple_id": triple_id,
                    "rotation": rot,
                    "is_variable_length": is_var,
                }
            )
            idx += 1
        triple_id += 1
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_anchor_bind_4slot(n: int = 240, seed: int = 42) -> list[dict[str, Any]]:
    """Build 4-slot Person-Profession Anchor-Bind records for K=4 slot-3 diff coverage.

    Uses the exact same disjoint ANCHOR_BIND_PEOPLE and ANCHOR_BIND_PROFESSIONS pools.
    """
    rng = random.Random(seed + 101)
    records: list[dict[str, Any]] = []
    idx = 0
    quad_id = 0
    while idx < n:
        people = rng.sample(ANCHOR_BIND_PEOPLE, 4)
        profs = rng.sample(ANCHOR_BIND_PROFESSIONS, 4)
        for rot in range(4):
            if idx >= n:
                break
            rot_people = [people[(k + rot) % 4] for k in range(4)]
            rot_profs = [profs[(k + rot) % 4] for k in range(4)]
            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []
            for k in range(4):
                if k > 0:
                    parts.append(" ")
                _append_span(parts, entity_spans, rot_people[k], slot=k, role="entity")
                parts.append(" works as a ")
                _append_span(parts, attr_spans, rot_profs[k], slot=k, role="attr")
                parts.append(".")
            query_slot = idx % 4
            parts.append(
                f" Question: What is {rot_people[query_slot]}'s profession? "
                f"Answer: {rot_people[query_slot]} works as a"
            )
            records.append(
                {
                    "id": f"anchor_bind4_{idx:05d}",
                    "prompt": "".join(parts),
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": rot_profs[query_slot],
                    "slot_answers": rot_profs,
                    "num_slots": 4,
                    "domain": "Person-Profession",
                    "split": "anchor",
                    "triple_id": quad_id,
                    "rotation": rot,
                    "is_variable_length": False,
                }
            )
            idx += 1
        quad_id += 1
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def _filter_pool(pool: Sequence[str], tokenizers: Sequence[Any] | None) -> list[str]:
    if not tokenizers:
        return list(pool)
    filtered = filter_shared_single_token_words(pool, tokenizers)
    if len(filtered) < 4:
        raise ValueError(f"Too few shared single-token words remaining ({len(filtered)}) from pool of {len(pool)}")
    return filtered


def _make_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Name-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Animal-Country":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is from ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown D1 domain: {domain}")

    q_ent = entities[query_slot]
    if domain == "Name-City":
        parts.append(f" Question: Where does {q_ent} live? Answer: {q_ent} lives in")
    elif domain == "Object-Color":
        parts.append(f" Question: What color is the {q_ent}? Answer: The {q_ent} is")
    elif domain == "Animal-Country":
        parts.append(f" Question: Where is the {q_ent} from? Answer: The {q_ent} is from")

    return {
        "id": rec_id,
        "prompt": "".join(parts),
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_d1_clean(
    test_per_domain: int = 500,
    val_per_domain: int = 100,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D1-Clean: 3 domains x (500 test + 100 val), K in {2, 3, 4}, single-token entities/attrs."""
    rng = random.Random(seed)
    domain_pools = {
        "Name-City": (_filter_pool(EVAL_NAMES, tokenizers), _filter_pool(EVAL_CITIES, tokenizers)),
        "Object-Color": (_filter_pool(EVAL_OBJECTS, tokenizers), _filter_pool(EVAL_COLORS, tokenizers)),
        "Animal-Country": (_filter_pool(EVAL_ANIMALS, tokenizers), _filter_pool(EVAL_COUNTRIES, tokenizers)),
    }
    records: list[dict[str, Any]] = []
    for domain, (ent_pool, attr_pool) in domain_pools.items():
        for split, count in (("val", val_per_domain), ("test", test_per_domain)):
            for i in range(count):
                k_slots = [2, 3, 4][i % 3]
                entities = rng.sample(ent_pool, k_slots)
                attrs = rng.sample(attr_pool, k_slots)
                query_slot = (i // 3) % k_slots
                rec_id = f"d1_{domain.lower().replace('-', '_')}_{split}_{i:04d}"
                records.append(_make_d1_record(rec_id, domain, entities, attrs, query_slot, split))
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_d2_posfree(
    n_test: int = 500,
    n_val: int = 100,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D2-PosFree: random 5-40 token neutral modifier clauses + 50% inverted/passive syntax."""
    rng = random.Random(seed + 1)
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)
    animals = _filter_pool(EVAL_ANIMALS, tokenizers)
    countries = _filter_pool(EVAL_COUNTRIES, tokenizers)
    domains = ["Name-City", "Object-Color", "Animal-Country"]
    pools = {
        "Name-City": (names, cities),
        "Object-Color": (objects, colors),
        "Animal-Country": (animals, countries),
    }

    records: list[dict[str, Any]] = []
    for split, count in (("val", n_val), ("test", n_test)):
        for i in range(count):
            domain = domains[i % len(domains)]
            ent_pool, attr_pool = pools[domain]
            k_slots = [2, 3, 4][i % 3]
            entities = rng.sample(ent_pool, k_slots)
            attrs = rng.sample(attr_pool, k_slots)
            query_slot = (i // 3) % k_slots
            is_inverted = (i % 2) == 1

            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []
            filler_words_total = 0

            for k in range(k_slots):
                if k > 0:
                    n_clauses = rng.choice([1, 2, 3])
                    filler = " ".join(rng.sample(NEUTRAL_FILLER_CLAUSES, n_clauses)).capitalize() + "."
                    filler_words_total += len(filler.split())
                    parts.append(" " + filler + " ")
                if domain == "Name-City":
                    if is_inverted:
                        parts.append("In ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(" currently lives ")
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(".")
                    else:
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(" currently lives in ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(".")
                elif domain == "Object-Color":
                    if is_inverted:
                        parts.append("Painted ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(" is the ")
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(".")
                    else:
                        parts.append("The ")
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(" is colored ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(".")
                else:
                    if is_inverted:
                        parts.append("Native to ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(" is the ")
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(".")
                    else:
                        parts.append("The ")
                        _append_span(parts, entity_spans, entities[k], k, "entity")
                        parts.append(" comes from ")
                        _append_span(parts, attr_spans, attrs[k], k, "attr")
                        parts.append(".")

            q_ent = entities[query_slot]
            if domain == "Name-City":
                parts.append(f" Question: Where does {q_ent} live? Answer: {q_ent} lives in")
            elif domain == "Object-Color":
                parts.append(f" Question: What color is the {q_ent}? Answer: The {q_ent} is")
            else:
                parts.append(f" Question: Where is the {q_ent} from? Answer: The {q_ent} is from")

            records.append(
                {
                    "id": f"d2_posfree_{split}_{i:04d}",
                    "prompt": "".join(parts),
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": attrs[query_slot],
                    "slot_answers": attrs,
                    "num_slots": k_slots,
                    "domain": domain,
                    "split": split,
                    "is_inverted": is_inverted,
                    "filler_tokens_approx": filler_words_total,
                }
            )
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_d3_complex(
    test_per_subset: int = 500,
    val_per_subset: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D3-Complex: (1) multitoken, (2) ternary Name-Country-Hobby, (3) zh<->en crosslingual."""
    rng = random.Random(seed + 2)
    records: list[dict[str, Any]] = []

    # Subset 1: Multi-token compound names/places (last-token intervention)
    for split, count in (("val", val_per_subset), ("test", test_per_subset)):
        for i in range(count):
            k_slots = [2, 3][i % 2]
            entities = rng.sample(EVAL_MULTITOKEN_NAMES, k_slots)
            attrs = rng.sample(EVAL_MULTITOKEN_PLACES, k_slots)
            query_slot = (i // 2) % k_slots
            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []
            for k in range(k_slots):
                if k > 0:
                    parts.append(" ")
                _append_span(parts, entity_spans, entities[k], k, "entity")
                parts.append(" resides in ")
                _append_span(parts, attr_spans, attrs[k], k, "attr")
                parts.append(".")
            q_ent = entities[query_slot]
            parts.append(f" Question: Where does {q_ent} reside? Answer: {q_ent} resides in")
            records.append(
                {
                    "id": f"d3_multitoken_{split}_{i:04d}",
                    "prompt": "".join(parts),
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": attrs[query_slot],
                    "slot_answers": attrs,
                    "num_slots": k_slots,
                    "domain": "D3-multitoken",
                    "subset": "multitoken",
                    "split": split,
                }
            )

    # Subset 2: Ternary binding Name-Country-Hobby
    for split, count in (("val", val_per_subset), ("test", test_per_subset)):
        for i in range(count):
            k_slots = [2, 3][i % 2]
            names = rng.sample(EVAL_NAMES, k_slots)
            countries = rng.sample(EVAL_COUNTRIES, k_slots)
            hobbies = rng.sample(EVAL_HOBBIES, k_slots)
            query_slot = (i // 2) % k_slots
            query_mode = i % 2  # 0: ask hobby given name+country; 1: ask country given name+hobby
            parts = []
            entity_spans = []
            attr_spans = []
            secondary_attr_spans: list[dict[str, Any]] = []
            for k in range(k_slots):
                if k > 0:
                    parts.append(" ")
                _append_span(parts, entity_spans, names[k], k, "entity")
                parts.append(" is from ")
                if query_mode == 0:
                    _append_span(parts, secondary_attr_spans, countries[k], k, "secondary_attr")
                    parts.append(" and enjoys ")
                    _append_span(parts, attr_spans, hobbies[k], k, "attr")
                else:
                    _append_span(parts, attr_spans, countries[k], k, "attr")
                    parts.append(" and enjoys ")
                    _append_span(parts, secondary_attr_spans, hobbies[k], k, "secondary_attr")
                parts.append(".")
            q_name = names[query_slot]
            if query_mode == 0:
                q_c = countries[query_slot]
                parts.append(
                    f" Question: What hobby does {q_name} from {q_c} enjoy? "
                    f"Answer: {q_name} enjoys"
                )
                slot_answers = hobbies
            else:
                q_h = hobbies[query_slot]
                parts.append(
                    f" Question: Which country is {q_name}, who enjoys {q_h}, from? "
                    f"Answer: {q_name} is from"
                )
                slot_answers = countries
            records.append(
                {
                    "id": f"d3_ternary_{split}_{i:04d}",
                    "prompt": "".join(parts),
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "secondary_attr_spans": secondary_attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": slot_answers[query_slot],
                    "slot_answers": slot_answers,
                    "num_slots": k_slots,
                    "domain": "D3-ternary",
                    "subset": "ternary",
                    "query_mode": "name_country_to_hobby" if query_mode == 0 else "name_hobby_to_country",
                    "split": split,
                }
            )

    # Subset 3: Cross-lingual Zh <-> En binding
    for split, count in (("val", val_per_subset), ("test", test_per_subset)):
        for i in range(count):
            k_slots = [2, 3][i % 2]
            name_pairs = rng.sample(EVAL_ZH_EN_NAMES, k_slots)
            city_pairs = rng.sample(EVAL_ZH_EN_CITIES, k_slots)
            query_slot = (i // 2) % k_slots
            direction = "zh2en" if (i % 2 == 0) else "en2zh"

            # Build both parallel Chinese and English contexts
            zh_parts: list[str] = []
            zh_ent_spans: list[dict[str, Any]] = []
            zh_attr_spans: list[dict[str, Any]] = []
            en_parts: list[str] = []
            en_ent_spans: list[dict[str, Any]] = []
            en_attr_spans: list[dict[str, Any]] = []

            for k in range(k_slots):
                if k > 0:
                    zh_parts.append(" ")
                    en_parts.append(" ")
                _append_span(zh_parts, zh_ent_spans, name_pairs[k][0], k, "entity")
                zh_parts.append("住在")
                _append_span(zh_parts, zh_attr_spans, city_pairs[k][0], k, "attr")
                zh_parts.append("。")

                _append_span(en_parts, en_ent_spans, name_pairs[k][1], k, "entity")
                en_parts.append(" lives in ")
                _append_span(en_parts, en_attr_spans, city_pairs[k][1], k, "attr")
                en_parts.append(".")

            if direction == "zh2en":
                zh_parts.append(f" 问题：{name_pairs[query_slot][0]}住在哪里？回答：{name_pairs[query_slot][0]}住在")
                en_parts.append(f" Question: Where does {name_pairs[query_slot][1]} live? Answer: {name_pairs[query_slot][1]} lives in")
                records.append(
                    {
                        "id": f"d3_crosslingual_{split}_{i:04d}",
                        "prompt": "".join(en_parts),
                        "source_lang_prompt": "".join(zh_parts),
                        "entity_spans": en_ent_spans,
                        "attr_spans": en_attr_spans,
                        "source_entity_spans": zh_ent_spans,
                        "source_attr_spans": zh_attr_spans,
                        "query_slot": query_slot,
                        "gold_answer": city_pairs[query_slot][1],
                        "slot_answers": [c[1] for c in city_pairs],
                        "num_slots": k_slots,
                        "domain": "D3-crosslingual",
                        "subset": "crosslingual",
                        "direction": direction,
                        "split": split,
                    }
                )
            else:
                zh_parts.append(f" 问题：{name_pairs[query_slot][0]}住在哪里？回答：{name_pairs[query_slot][0]}住在")
                en_parts.append(f" Question: Where does {name_pairs[query_slot][1]} live? Answer: {name_pairs[query_slot][1]} lives in")
                records.append(
                    {
                        "id": f"d3_crosslingual_{split}_{i:04d}",
                        "prompt": "".join(zh_parts),
                        "source_lang_prompt": "".join(en_parts),
                        "entity_spans": zh_ent_spans,
                        "attr_spans": zh_attr_spans,
                        "source_entity_spans": en_ent_spans,
                        "source_attr_spans": en_attr_spans,
                        "query_slot": query_slot,
                        "gold_answer": city_pairs[query_slot][0],
                        "slot_answers": [c[0] for c in city_pairs],
                        "num_slots": k_slots,
                        "domain": "D3-crosslingual",
                        "subset": "crosslingual",
                        "direction": direction,
                        "split": split,
                    }
                )
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_d4_natural(
    n_test: int = 500,
    n_val: int = 100,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D4-Natural: 50% Box-Tracking entity state tracking + 50% natural prose narratives."""
    rng = random.Random(seed + 3)
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    hobbies = _filter_pool(EVAL_HOBBIES, tokenizers)
    containers = _filter_pool(EVAL_CONTAINERS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)

    records: list[dict[str, Any]] = []
    for split, count in (("val", n_val), ("test", n_test)):
        for i in range(count):
            is_tracking = (i % 2) == 0
            k_slots = [2, 3][i % 2]
            query_slot = (i // 2) % k_slots
            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []

            if is_tracking:
                chosen_boxes = rng.sample(containers, k_slots)
                chosen_items = rng.sample(items, k_slots)
                for k in range(k_slots):
                    if k > 0:
                        parts.append(" ")
                    parts.append("The ")
                    _append_span(parts, entity_spans, chosen_boxes[k], k, "entity")
                    parts.append(" contains the ")
                    _append_span(parts, attr_spans, chosen_items[k], k, "attr")
                    parts.append(".")
                # Distractor inspection sentence (does not move items)
                parts.append(
                    f" Later, someone inspected the {chosen_boxes[0]} without changing its contents."
                )
                q_box = chosen_boxes[query_slot]
                parts.append(f" Question: What is inside the {q_box}? Answer: Inside the {q_box} is the")
                records.append(
                    {
                        "id": f"d4_natural_{split}_{i:04d}",
                        "prompt": "".join(parts),
                        "entity_spans": entity_spans,
                        "attr_spans": attr_spans,
                        "query_slot": query_slot,
                        "gold_answer": chosen_items[query_slot],
                        "slot_answers": chosen_items,
                        "num_slots": k_slots,
                        "domain": "D4-EntityTracking",
                        "subset": "entity_tracking",
                        "split": split,
                    }
                )
            else:
                chosen_names = rng.sample(names, k_slots)
                chosen_cities = rng.sample(cities, k_slots)
                chosen_hobbies = rng.sample(hobbies, k_slots)
                narrative_templates = [
                    lambda k, n, c, h: (
                        parts.append("During the autumn conference, ") if k == 0 else parts.append(" Meanwhile, "),
                        _append_span(parts, entity_spans, n, k, "entity"),
                        parts.append(" arrived from "),
                        _append_span(parts, attr_spans, c, k, "attr"),
                        parts.append(f" after spending the weekend practicing {h}."),
                    ),
                    lambda k, n, c, h: (
                        parts.append("In a quiet neighborhood café, ") if k == 0 else parts.append(" Across the table, "),
                        _append_span(parts, entity_spans, n, k, "entity"),
                        parts.append(f" spoke fondly about {h} and daily life back in "),
                        _append_span(parts, attr_spans, c, k, "attr"),
                        parts.append("."),
                    ),
                ]
                for k in range(k_slots):
                    tmpl_fn = narrative_templates[(i + k) % len(narrative_templates)]
                    tmpl_fn(k, chosen_names[k], chosen_cities[k], chosen_hobbies[k])
                q_name = chosen_names[query_slot]
                parts.append(f" Question: Where is {q_name} from? Answer: {q_name} is from")
                records.append(
                    {
                        "id": f"d4_natural_{split}_{i:04d}",
                        "prompt": "".join(parts),
                        "entity_spans": entity_spans,
                        "attr_spans": attr_spans,
                        "query_slot": query_slot,
                        "gold_answer": chosen_cities[query_slot],
                        "slot_answers": chosen_cities,
                        "num_slots": k_slots,
                        "domain": "D4-Narrative",
                        "subset": "natural_narrative",
                        "split": split,
                    }
                )
    return records


def _make_paper_d1_record(
    rec_id: str,
    domain: str,
    entities: list[str],
    attrs: list[str],
    query_slot: int,
    ntp_query_slot: int,
    split: str,
) -> dict[str, Any]:
    parts: list[str] = []
    entity_spans: list[dict[str, Any]] = []
    attr_spans: list[dict[str, Any]] = []
    k_slots = len(entities)
    for k in range(k_slots):
        if k > 0:
            parts.append(" ")
        if domain == "Person-City":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Person-Profession":
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" works as a ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Object-Box":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is inside the ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        elif domain == "Entity-Color":
            parts.append("The ")
            _append_span(parts, entity_spans, entities[k], k, "entity")
            parts.append(" is ")
            _append_span(parts, attr_spans, attrs[k], k, "attr")
            parts.append(".")
        else:
            raise ValueError(f"Unknown paper D1 domain: {domain}")

    ctx = "".join(parts)

    def _q_suffix(slot_idx: int) -> str:
        qe = entities[slot_idx]
        if domain == "Person-City":
            return f" Question: Where does {qe} live? Answer: {qe} lives in"
        if domain == "Person-Profession":
            return f" Question: What is {qe}'s job? Answer: {qe} works as a"
        if domain == "Object-Box":
            return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
        return f" Question: What color is the {qe}? Answer: The {qe} is"

    return {
        "id": rec_id,
        "prompt": ctx + _q_suffix(query_slot),
        "ntp_prompt": ctx + _q_suffix(ntp_query_slot),
        "ntp_query_slot": ntp_query_slot,
        "ntp_gold_answer": attrs[ntp_query_slot],
        "entity_spans": entity_spans,
        "attr_spans": attr_spans,
        "query_slot": query_slot,
        "gold_answer": attrs[query_slot],
        "slot_answers": attrs,
        "num_slots": k_slots,
        "domain": domain,
        "split": split,
    }


def build_paper_full_binding_datasets(
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    n_anchor_sem: int = 2000,
    n_anchor_bind_triples: int = 600,
    n_anchor_bind_4slot_quads: int = 200,
    n_val_bind: int = 200,
    n_d1: int = 400,
    n_d2: int = 400,
    n_d3: int = 300,
    n_d4: int = 300,
) -> dict[str, list[dict[str, Any]]]:
    """Build all paper-full Anchor & D1-D4 binding datasets with 5-tokenizer single-token filtering."""
    # Filter Anchor-Sem entity pools so all Anchor-Sem entities are shared single-token
    if tokenizers:
        sem_countries = filter_shared_single_token_words(ANCHOR_COUNTRIES, tokenizers) or list(ANCHOR_COUNTRIES)
        sem_cities = filter_shared_single_token_words(ANCHOR_CITIES, tokenizers) or list(ANCHOR_CITIES)
        sem_people = filter_shared_single_token_words(ANCHOR_PEOPLE, tokenizers) or list(ANCHOR_PEOPLE)
        sem_species = filter_shared_single_token_words(ANCHOR_SPECIES, tokenizers) or list(ANCHOR_SPECIES)
        sem_objects = filter_shared_single_token_words(ANCHOR_OBJECTS, tokenizers) or list(ANCHOR_OBJECTS)
    else:
        sem_countries, sem_cities, sem_people, sem_species, sem_objects = (
            ANCHOR_COUNTRIES, ANCHOR_CITIES, ANCHOR_PEOPLE, ANCHOR_SPECIES, ANCHOR_OBJECTS
        )

    rng = random.Random(seed)
    cat_pools = {
        "country": (
            sem_countries,
            [
                "Geographers often study {e} in regional atlas surveys.",
                "Travelers frequently mention {e} when planning long routes.",
                "Many historical maps highlight the borders of {e} clearly.",
                "Economic reports regularly cite statistics from {e} each year.",
            ],
        ),
        "city": (
            sem_cities,
            [
                "The railway network connects {e} with neighboring towns.",
                "Visitors often admire the public squares in {e} during spring.",
                "Regional archives preserve early photographs of {e} carefully.",
                "Cultural festivals attract guests to {e} every autumn.",
            ],
        ),
        "person": (
            sem_people,
            [
                "Lectures on intellectual history frequently mention {e} early on.",
                "University libraries keep classic volumes attributed to {e}.",
                "Biographers examine notebooks associated with {e} with great care.",
                "Seminars often revisit foundational ideas linked to {e}.",
            ],
        ),
        "species": (
            sem_species,
            [
                "Field biologists recorded sightings of the {e} along the coast.",
                "Natural history guides illustrate the {e} in detailed plates.",
                "Ecological surveys track the seasonal range of the {e}.",
                "Museum collections preserve specimens of the {e} for study.",
            ],
        ),
        "object": (
            sem_objects,
            [
                "The workshop shelf holds a clean {e} ready for inspection.",
                "An inventory ledger lists a wooden or metal {e} in storage.",
                "Technicians placed the {e} neatly beside the workbench.",
                "A catalog entry describes the weight and shape of the {e}.",
            ],
        ),
    }
    cats = list(cat_pools.keys())
    anchor_sem: list[dict[str, Any]] = []
    for idx in range(n_anchor_sem):
        cat = cats[idx % len(cats)]
        pool, tmpls = cat_pools[cat]
        ent = pool[(idx // len(cats) + rng.randrange(len(pool))) % len(pool)]
        tmpl = tmpls[rng.randrange(len(tmpls))]
        pre, suf = tmpl.split("{e}")
        parts: list[str] = [pre]
        spans: list[dict[str, Any]] = []
        _append_span(parts, spans, ent, 0, "entity")
        parts.append(suf)
        anchor_sem.append(
            {
                "id": f"anchor_sem_{idx:05d}",
                "prompt": "".join(parts),
                "entity_spans": spans,
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": ent,
                "slot_answers": [ent],
                "num_slots": 1,
                "domain": f"anchor_sem_{cat}",
                "split": "anchor",
            }
        )

    anchor_bind = build_anchor_bind(n=n_anchor_bind_triples * 3, seed=seed)
    anchor_bind_4 = build_anchor_bind_4slot(n=n_anchor_bind_4slot_quads * 4, seed=seed)

    # Filtered evaluation pools
    names = _filter_pool(EVAL_NAMES, tokenizers)
    cities = _filter_pool(EVAL_CITIES, tokenizers)
    profs = _filter_pool(EVAL_PROFESSIONS, tokenizers)
    items = _filter_pool(EVAL_ITEMS, tokenizers)
    boxes = _filter_pool(EVAL_CONTAINERS, tokenizers)
    objects = _filter_pool(EVAL_OBJECTS, tokenizers)
    colors = _filter_pool(EVAL_COLORS, tokenizers)

    domain_pools = {
        "Person-City": (names, cities),
        "Person-Profession": (names, profs),
        "Object-Box": (items, boxes),
        "Entity-Color": (objects, colors),
    }
    domains = list(domain_pools.keys())

    # val_bind (N=200) & D1-Clean (N=400), K in {3, 4} so NTP slot >= 2 always exists
    val_bind: list[dict[str, Any]] = []
    d1_clean: list[dict[str, Any]] = []
    for split, total, target_list, s_off in (
        ("val", n_val_bind, val_bind, 900),
        ("test", n_d1, d1_clean, 100),
    ):
        r_local = random.Random(seed + s_off)
        per_dom = total // len(domains)
        idx_cnt = 0
        for dom in domains:
            ep, ap = domain_pools[dom]
            for i in range(per_dom):
                k_slots = 3 if (i % 2 == 0) else 4
                ents = r_local.sample(ep, k_slots)
                attrs = r_local.sample(ap, k_slots)
                q_slot = i % 2  # query 0 or 1 so local_swap (0<->1) flips it!
                ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))
                rec_id = f"{'val_bind' if split == 'val' else 'd1'}_{dom.lower().replace('-', '_')}_{idx_cnt:04d}"
                target_list.append(
                    _make_paper_d1_record(rec_id, dom, ents, attrs, q_slot, ntp_slot, split)
                )
                idx_cnt += 1

    # D2-PosFree (N=400): randomized clause order + inverted/passive + 5-40 token fillers, K in {3, 4}
    r_d2 = random.Random(seed + 200)
    d2_posfree: list[dict[str, Any]] = []
    for i in range(n_d2):
        dom = domains[i % len(domains)]
        ep, ap = domain_pools[dom]
        k_slots = 3 if (i % 2 == 0) else 4
        ents = r_d2.sample(ep, k_slots)
        attrs = r_d2.sample(ap, k_slots)
        slot_order = list(range(k_slots))
        r_d2.shuffle(slot_order)
        is_inv = (i % 2) == 1
        parts = []
        ent_spans: list[dict[str, Any]] = []
        attr_spans: list[dict[str, Any]] = []
        for pos_idx, k in enumerate(slot_order):
            if pos_idx > 0:
                n_cl = r_d2.choice([1, 2])
                filler = " ".join(r_d2.sample(NEUTRAL_FILLER_CLAUSES, n_cl)).capitalize() + "."
                parts.append(" " + filler + " ")
            if dom == "Person-City":
                if is_inv:
                    parts.append("In ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" currently resides ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" currently resides in ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Person-Profession":
                if is_inv:
                    parts.append("Working as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is employed as a ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            elif dom == "Object-Box":
                if is_inv:
                    parts.append("Inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" sits the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" sits inside the ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")
            else:
                if is_inv:
                    parts.append("Painted ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(" is the ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(".")
                else:
                    parts.append("The ")
                    _append_span(parts, ent_spans, ents[k], pos_idx, "entity")
                    parts.append(" is colored ")
                    _append_span(parts, attr_spans, attrs[k], pos_idx, "attr")
                    parts.append(".")

        ctx = "".join(parts)
        ordered_ents = [ents[k] for k in slot_order]
        ordered_attrs = [attrs[k] for k in slot_order]
        q_slot = i % 2
        ntp_slot = 2 if k_slots == 3 else (2 + (i % 2))

        def _d2_q(s_idx: int) -> str:
            qe = ordered_ents[s_idx]
            if dom == "Person-City":
                return f" Question: Where does {qe} reside? Answer: {qe} resides in"
            if dom == "Person-Profession":
                return f" Question: What is {qe}'s job? Answer: {qe} works as a"
            if dom == "Object-Box":
                return f" Question: Which container holds the {qe}? Answer: The {qe} is inside the"
            return f" Question: What color is the {qe}? Answer: The {qe} is"

        d2_posfree.append(
            {
                "id": f"d2_posfree_test_{i:04d}",
                "prompt": ctx + _d2_q(q_slot),
                "ntp_prompt": ctx + _d2_q(ntp_slot),
                "ntp_query_slot": ntp_slot,
                "ntp_gold_answer": ordered_attrs[ntp_slot],
                "entity_spans": ent_spans,
                "attr_spans": attr_spans,
                "query_slot": q_slot,
                "gold_answer": ordered_attrs[q_slot],
                "slot_answers": ordered_attrs,
                "num_slots": k_slots,
                "domain": dom,
                "split": "test",
                "is_inverted": is_inv,
            }
        )

    # D3-Complex (N=300: 100 multitoken + 100 ternary Person-City-Object + 100 zh<->en crosslingual)
    r_d3 = random.Random(seed + 300)
    per_d3 = n_d3 // 3
    d3_complex: list[dict[str, Any]] = []
    # 3a. Multitoken (K=3)
    for i in range(per_d3):
        ents = r_d3.sample(EVAL_MULTITOKEN_NAMES, 3)
        attrs = r_d3.sample(EVAL_MULTITOKEN_PLACES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, ents[k], k, "entity")
            parts.append(" resides in ")
            _append_span(parts, attr_sp, attrs[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        d3_complex.append(
            {
                "id": f"d3_multitoken_{i:04d}",
                "prompt": ctx + f" Question: Where does {ents[q_slot]} reside? Answer: {ents[q_slot]} resides in",
                "ntp_prompt": ctx + f" Question: Where does {ents[2]} reside? Answer: {ents[2]} resides in",
                "ntp_query_slot": 2,
                "ntp_gold_answer": attrs[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": attrs[q_slot],
                "slot_answers": attrs,
                "num_slots": 3,
                "domain": "D3-multitoken",
                "subset": "multitoken",
                "split": "test",
            }
        )

    # 3b. Ternary Person-City-Object (K=3)
    for i in range(per_d3):
        p_names = r_d3.sample(names, 3)
        p_cities = r_d3.sample(cities, 3)
        p_objs = r_d3.sample(objects, 3)
        q_mode = i % 2
        parts, ent_sp, attr_sp, sec_sp = [], [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, p_names[k], k, "entity")
            parts.append(" lives in ")
            if q_mode == 0:
                _append_span(parts, sec_sp, p_cities[k], k, "secondary_attr")
                parts.append(" and carries a ")
                _append_span(parts, attr_sp, p_objs[k], k, "attr")
            else:
                _append_span(parts, attr_sp, p_cities[k], k, "attr")
                parts.append(" and carries a ")
                _append_span(parts, sec_sp, p_objs[k], k, "secondary_attr")
            parts.append(".")
        ctx = "".join(parts)
        q_slot = i % 2
        slot_ans = p_objs if q_mode == 0 else p_cities

        def _t_q(s_idx: int) -> str:
            if q_mode == 0:
                return f" Question: What object does {p_names[s_idx]} in {p_cities[s_idx]} carry? Answer: {p_names[s_idx]} carries a"
            return f" Question: What city does {p_names[s_idx]}, who carries a {p_objs[s_idx]}, live in? Answer: {p_names[s_idx]} lives in"

        d3_complex.append(
            {
                "id": f"d3_ternary_{i:04d}",
                "prompt": ctx + _t_q(q_slot),
                "ntp_prompt": ctx + _t_q(2),
                "ntp_query_slot": 2,
                "ntp_gold_answer": slot_ans[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "secondary_attr_spans": sec_sp,
                "query_slot": q_slot,
                "gold_answer": slot_ans[q_slot],
                "slot_answers": slot_ans,
                "num_slots": 3,
                "domain": "D3-ternary",
                "subset": "ternary",
                "split": "test",
            }
        )

    # 3c. Cross-lingual Zh <-> En (K=3)
    for i in range(per_d3):
        n_pairs = r_d3.sample(EVAL_ZH_EN_NAMES, 3)
        c_pairs = r_d3.sample(EVAL_ZH_EN_CITIES, 3)
        direction = "zh2en" if (i % 2 == 0) else "en2zh"
        zh_parts, zh_ent, zh_attr = [], [], []
        en_parts, en_ent, en_attr = [], [], []
        for k in range(3):
            if k > 0:
                zh_parts.append(" ")
                en_parts.append(" ")
            _append_span(zh_parts, zh_ent, n_pairs[k][0], k, "entity")
            zh_parts.append("住在")
            _append_span(zh_parts, zh_attr, c_pairs[k][0], k, "attr")
            zh_parts.append("。")

            _append_span(en_parts, en_ent, n_pairs[k][1], k, "entity")
            en_parts.append(" lives in ")
            _append_span(en_parts, en_attr, c_pairs[k][1], k, "attr")
            en_parts.append(".")
        q_slot = i % 2
        if direction == "zh2en":
            en_ctx = "".join(en_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": en_ctx + f" Question: Where does {n_pairs[q_slot][1]} live? Answer: {n_pairs[q_slot][1]} lives in",
                    "ntp_prompt": en_ctx + f" Question: Where does {n_pairs[2][1]} live? Answer: {n_pairs[2][1]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][1],
                    "entity_spans": en_ent,
                    "attr_spans": en_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][1],
                    "slot_answers": [c[1] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )
        else:
            zh_ctx = "".join(zh_parts)
            d3_complex.append(
                {
                    "id": f"d3_crosslingual_{i:04d}",
                    "prompt": zh_ctx + f" 问题：{n_pairs[q_slot][0]}住在哪里？回答：{n_pairs[q_slot][0]}住在",
                    "ntp_prompt": zh_ctx + f" 问题：{n_pairs[2][0]}住在哪里？回答：{n_pairs[2][0]}住在",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_pairs[2][0],
                    "entity_spans": zh_ent,
                    "attr_spans": zh_attr,
                    "query_slot": q_slot,
                    "gold_answer": c_pairs[q_slot][0],
                    "slot_answers": [c[0] for c in c_pairs],
                    "num_slots": 3,
                    "domain": "D3-crosslingual",
                    "subset": "crosslingual",
                    "direction": direction,
                    "split": "test",
                }
            )

    # D4-Natural (N=300: 150 multi-step Box-Tracking + 150 natural narrative with distractors, K=3)
    r_d4 = random.Random(seed + 400)
    half_d4 = n_d4 // 2
    d4_natural: list[dict[str, Any]] = []
    for i in range(half_d4):
        c_boxes = r_d4.sample(boxes, 3)
        c_items = r_d4.sample(items, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("Initially, the ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" holds the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        parts.append(
            f" Next, a clerk checked the label on the {c_boxes[0]} and dusted the {c_boxes[1]} without moving anything inside."
        )
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_tracking_{i:04d}",
                "prompt": ctx + f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the",
                "ntp_prompt": ctx + f" Question: What is inside the {c_boxes[2]}? Answer: Inside the {c_boxes[2]} is the",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_items[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-EntityTracking",
                "subset": "entity_tracking",
                "split": "test",
            }
        )

    for i in range(n_d4 - half_d4):
        c_names = r_d4.sample(names, 3)
        c_cities = r_d4.sample(cities, 3)
        c_hobbies = r_d4.sample(EVAL_HOBBIES, 3)
        parts, ent_sp, attr_sp = [], [], []
        for k in range(3):
            if k == 0:
                parts.append("During the autumn conference, ")
            elif k == 1:
                parts.append(" Later that afternoon, ")
            else:
                parts.append(" Meanwhile, at the reception, ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(f" discussed {c_hobbies[k]} before returning home to ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        parts.append(" Several guests admired the old clock in the lobby while waiting for dinner.")
        ctx = "".join(parts)
        q_slot = i % 2
        d4_natural.append(
            {
                "id": f"d4_narrative_{i:04d}",
                "prompt": ctx + f" Question: Where is {c_names[q_slot]} returning home to? Answer: {c_names[q_slot]} is returning to",
                "ntp_prompt": ctx + f" Question: Where is {c_names[2]} returning home to? Answer: {c_names[2]} is returning to",
                "ntp_query_slot": 2,
                "ntp_gold_answer": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 3,
                "domain": "D4-Narrative",
                "subset": "natural_narrative",
                "split": "test",
            }
        )

    return {
        "anchor_sem": anchor_sem,
        "anchor_bind": anchor_bind,
        "anchor_bind_4slot": anchor_bind_4,
        "val_bind": val_bind,
        "d1_clean": d1_clean,
        "d2_posfree": d2_posfree,
        "d3_complex": d3_complex,
        "d4_natural": d4_natural,
    }



def build_ikey_unlabeled_concept_pool(
    n: int = 8000,
    seed: int = 42,
    eval_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build N=8,000 diverse unlabeled entity/noun-phrase prompts strictly disjoint from D1-D6."""
    from src.data.vocab_filter import assert_disjoint_vocab

    eval_terms: set[str] = set()
    if eval_records is not None:
        for rec in eval_records:
            for sp in rec.get("entity_spans", []):
                eval_terms.add(str(sp.get("text", "")).strip().lower())
            for sp in rec.get("attr_spans", []):
                eval_terms.add(str(sp.get("text", "")).strip().lower())
            if rec.get("gold_answer"):
                eval_terms.add(str(rec["gold_answer"]).strip().lower())
            for a in rec.get("slot_answers", []):
                eval_terms.add(str(a).strip().lower())

    def _keep(w: str) -> bool:
        return w.strip().lower() not in eval_terms

    rng = random.Random(seed + 8000)
    f_countries = [w for w in ANCHOR_COUNTRIES if _keep(w)]
    f_cities = [w for w in ANCHOR_CITIES if _keep(w)]
    f_people = [w for w in ANCHOR_PEOPLE if _keep(w)]
    f_species = [w for w in ANCHOR_SPECIES if _keep(w)]
    f_objects = [w for w in ANCHOR_OBJECTS if _keep(w)]
    f_bpeople = [w for w in ANCHOR_BIND_PEOPLE if _keep(w)]
    f_bprof = [w for w in ANCHOR_BIND_PROFESSIONS if _keep(w)]

    base_words = f_countries + f_cities + f_people + f_species + f_objects + f_bpeople + f_bprof
    modifiers = [
        "northern", "southern", "eastern", "western", "central", "coastal",
        "alpine", "modern", "classical", "historic", "regional", "urban",
        "rural", "maritime", "industrial", "academic", "traditional", "vintage",
        "wooden", "ceramic", "metallic", "woven", "painted", "polished",
        "seasonal", "tropical", "arctic", "desert", "river", "mountain",
        "morning", "evening", "winter", "summer", "autumn", "spring",
        "local", "public", "private", "civic", "federal", "royal",
        "quiet", "crowded", "distant", "nearby", "familiar", "rare",
        "simple", "ornate", "heavy", "light", "sturdy", "fragile",
    ]
    templates = [
        ("Historically, ", " appears in archival records."),
        ("In reference guides, ", " is described clearly."),
        ("Scholars frequently examine ", " in comparative studies."),
        ("Travelers often note ", " when documenting routes."),
        ("During lectures, ", " serves as a standard example."),
        ("Across textbooks, ", " illustrates a distinct category."),
        ("In museum catalogs, ", " is listed with detailed notes."),
        ("Researchers classify ", " according to shared features."),
        ("Observers sometimes compare ", " with neighboring cases."),
        ("Standard summaries mention ", " early in the chapter."),
    ]

    # Build unique phrases (base_words + modifier+noun combinations)
    phrases: list[str] = list(base_words)
    for mod in modifiers:
        for w in f_species + f_objects + f_bprof:
            phrases.append(f"{mod} {w}")
        for w in f_cities + f_countries:
            phrases.append(f"{mod} {w}")
    rng.shuffle(phrases)

    records: list[dict[str, Any]] = []
    for i in range(n):
        phrase = phrases[i % len(phrases)]
        pref, suff = templates[(i // len(phrases) + i) % len(templates)]
        prompt = f"{pref}{phrase}{suff}"
        c_start = len(pref)
        c_end = c_start + len(phrase)
        records.append(
            {
                "id": f"ikey_pool_{i:05d}",
                "prompt": prompt,
                "entity_spans": [{"text": phrase, "char_start": c_start, "char_end": c_end, "slot": 0, "role": "entity"}],
                "attr_spans": [],
                "query_slot": 0,
                "gold_answer": phrase,
                "slot_answers": [phrase],
                "num_slots": 1,
                "domain": "iKey-UnlabeledPool",
                "split": "train",
            }
        )

    if eval_records is not None:
        assert_disjoint_vocab(records, eval_records)
    return records
