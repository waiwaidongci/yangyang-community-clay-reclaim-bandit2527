"""Per-shift mud-unloading tickets with scale-bias calibration and bin planning.

A shift owns a small set of scales (at most four).  Every scale has one constant
integer bias ``b`` in ``[-50, 50]`` for the whole shift: ``reading = actual + b``.
Calibration notes and opening weighings are reduced to interval / difference
constraints over the bias variables and one stock variable per main bin.  Bounds
propagation over those monotone two-variable constraints yields the exact
feasible hull; greedy instantiation produces a concrete whole-shift witness.

At most one calibration note may be a copying mistake, so feasibility is the
union of the full note set and every single-note exclusion.  Ticket planning is
conservative bin packing against the fullest feasible opening stock, returning
the Pareto frontier of (returned tickets, borrowed spare bins).
"""
import json

from ..codec import encode
from ..errors import ServiceError
from .editions import identifier, integer

MAX_SCALES = 4
MAX_NOTES = 12
MAX_TICKETS = 12
MAX_BIAS = 50
BIN_CAPACITY = 2000


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _range(value, label):
    """Accept a point integer or an inclusive ``[low, high]`` integer range."""
    if type(value) is int:
        return [value, value]
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'{label} must be an integer or a two-item inclusive range')
    low, high = value
    if type(low) is not int or type(high) is not int or low > high:
        raise ValueError(f'{label} must order low before high')
    if not -100_000 <= low <= high <= 100_000:
        raise ValueError(f'{label} is outside the supported gram range')
    return [low, high]


def _scales(data):
    raw = data.get('scales', [])
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_SCALES:
        raise ValueError(f'a shift needs 1–{MAX_SCALES} scales')
    scales = []
    for item in raw:
        scales.append(identifier(item, 'scale'))
    if len(set(scales)) != len(scales):
        raise ValueError('scale identifiers must be unique')
    return scales


def _bins(data, shift_area):
    raw = data.get('bins', [])
    if not isinstance(raw, list) or not 1 <= len(raw) <= 24:
        raise ValueError('a shift needs 1–24 bins')
    bins = {}
    for position, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError('bin entry must be an object')
        bin_id = identifier(item['bin'], 'bin')
        kind = item.get('kind', 'main')
        if kind not in ('main', 'spare'):
            raise ValueError('bin kind must be main or spare')
        area = identifier(item['area'], 'area')
        if kind == 'main' and area != shift_area:
            raise ValueError(f'main bin {bin_id} must belong to the shift kiln area')
        clays = item.get('clays', [])
        if not isinstance(clays, list) or not clays:
            raise ValueError(f'bin {bin_id} needs at least one accepted clay body')
        clays = [identifier(value, 'clay') for value in clays]
        if len(set(clays)) != len(clays):
            raise ValueError(f'bin {bin_id} lists a duplicated clay body')
        condition = identifier(item.get('condition', 'usable'), 'condition')
        capacity = integer(item.get('capacity_g', BIN_CAPACITY), 'capacity_g', 1, BIN_CAPACITY)
        if bin_id in bins:
            raise ValueError('bin identifiers must be unique')
        bins[bin_id] = {'bin': bin_id, 'kind': kind, 'area': area, 'clays': sorted(clays),
                        'condition': condition, 'capacity_g': capacity}
    return bins


def _weighings(data, scales, bins):
    raw = data.get('opening_weighings', [])
    if not isinstance(raw, list):
        raise ValueError('opening_weighings must be a list')
    seen_bins = set()
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError('opening weighing must be an object')
        bin_id = identifier(item['bin'], 'bin')
        scale = identifier(item['scale'], 'scale')
        if bin_id not in bins:
            raise ValueError(f'weighing references unknown bin {bin_id}')
        if scale not in scales:
            raise ValueError(f'weighing references unknown scale {scale}')
        if bins[bin_id]['kind'] == 'spare':
            raise ValueError(f'spare bin {bin_id} starts empty and cannot have opening mud')
        reading = integer(item['reading_g'], 'reading_g', 0, 100_000)
        seen_bins.add(bin_id)
        rows.append({'bin': bin_id, 'scale': scale, 'reading_g': reading})
    for bin_id, row in bins.items():
        if row['kind'] == 'main' and bin_id not in seen_bins:
            raise ValueError(f'main bin {bin_id} needs an opening weighing')
    return rows


def _note(item, scales, position):
    if not isinstance(item, dict):
        raise ValueError('calibration note must be an object')
    note_id = identifier(item['note'], 'note')
    kind = item.get('type')
    if kind == 'sealed':
        scale = identifier(item['scale'], 'scale')
        if scale not in scales:
            raise ValueError(f'note {note_id} references unknown scale {scale}')
        body = {'note': note_id, 'type': 'sealed', 'scale': scale,
                'certified_g': _range(item['certified_g'], 'certified_g'),
                'reading_g': _range(item['reading_g'], 'reading_g')}
    elif kind == 'difference':
        scale_a = identifier(item['scale_a'], 'scale_a')
        scale_b = identifier(item['scale_b'], 'scale_b')
        if scale_a not in scales or scale_b not in scales or scale_a == scale_b:
            raise ValueError(f'note {note_id} needs two distinct registered scales')
        if 'reading_a_g' not in item and 'difference_g' not in item:
            raise ValueError(f'note {note_id} needs readings or a recorded reading difference')
        body = {'note': note_id, 'type': 'difference', 'scale_a': scale_a, 'scale_b': scale_b}
        if 'reading_a_g' in item:
            body['reading_a_g'] = _range(item['reading_a_g'], 'reading_a_g')
            body['reading_b_g'] = _range(item['reading_b_g'], 'reading_b_g')
        if 'difference_g' in item:
            body['difference_g'] = _range(item['difference_g'], 'difference_g')
    else:
        raise ValueError(f'note {position} type must be sealed or difference')
    return body


def _notes(data, scales):
    raw = data.get('calibration_notes', [])
    if not isinstance(raw, list) or not 0 <= len(raw) <= MAX_NOTES:
        raise ValueError(f'a shift accepts 0–{MAX_NOTES} calibration notes')
    notes = []
    ids = set()
    for position, item in enumerate(raw, 1):
        body = _note(item, scales, position)
        if body['note'] in ids:
            raise ValueError('calibration note identifiers must be unique')
        ids.add(body['note'])
        notes.append(body)
    return notes


# ---------------------------------------------------------------------------
# Difference-constraint hull solver
# ---------------------------------------------------------------------------

class Hull:
    """Bounds hull for variables connected by interval/difference constraints."""

    def __init__(self, domains):
        self.domains = {name: list(span) for name, span in domains.items()}
        self.unary = []
        self.binary = []

    def add_unary(self, name, low, high):
        self.unary.append((name, low, high))

    def add_difference(self, a, b, low, high):
        # a - b in [low, high]
        self.binary.append((a, b, low, high))

    def add_sum(self, a, b, low, high):
        # a + b in [low, high]
        self.binary.append((a, b, low, high, True))

    def clone(self):
        other = Hull.__new__(Hull)
        other.domains = {name: list(span) for name, span in self.domains.items()}
        other.unary = list(self.unary)
        other.binary = list(self.binary)
        return other

    def propagate(self):
        changed = True
        while changed:
            changed = False
            for name, low, high in self.unary:
                span = self.domains[name]
                joined = [max(span[0], low), min(span[1], high)]
                if joined[0] > joined[1]:
                    return False
                if joined != span:
                    self.domains[name] = joined
                    changed = True
            for constraint in self.binary:
                if len(constraint) == 4:
                    a, b, low, high = constraint
                    span_a, span_b = self.domains[a], self.domains[b]
                    next_a = [max(span_a[0], low + span_b[0]), min(span_a[1], high + span_b[1])]
                    next_b = [max(span_b[0], span_a[0] - high), min(span_b[1], span_a[1] - low)]
                    candidates = ((a, next_a), (b, next_b))
                else:
                    a, b, low, high, _ = constraint
                    span_a, span_b = self.domains[a], self.domains[b]
                    next_a = [max(span_a[0], low - span_b[1]), min(span_a[1], high - span_b[0])]
                    next_b = [max(span_b[0], low - span_a[1]), min(span_b[1], high - span_a[0])]
                    candidates = ((a, next_a), (b, next_b))
                for name, joined in candidates:
                    if joined[0] > joined[1]:
                        return False
                    if joined != self.domains[name]:
                        self.domains[name] = joined
                        changed = True
        return True

    def witness(self, priority):
        """Greedily pin variables; return a concrete assignment or ``None``."""
        hull = self.clone()
        if not hull.propagate():
            return None
        assignment = {}
        for name in priority:
            if name in assignment:
                continue
            span = hull.domains[name]
            chosen = None
            for value in range(span[0], span[1] + 1):
                trial = hull.clone()
                trial.add_unary(name, value, value)
                if trial.propagate():
                    chosen = value
                    hull = trial
                    break
            if chosen is None:
                return None
            assignment[name] = chosen
        for name, span in hull.domains.items():
            assignment.setdefault(name, span[0])
        return assignment


def _note_constraints(note, hull):
    if note['type'] == 'sealed':
        certified = note['certified_g']
        reading = note['reading_g']
        # c + b = r with c in certified; a certified point nails the bias exactly.
        hull.add_unary(note['scale'], reading[0] - certified[1], reading[1] - certified[0])
        if certified[0] == certified[1] and reading[0] == reading[1]:
            hull.add_unary(note['scale'], reading[0] - certified[0], reading[0] - certified[0])
        return
    interval = None
    if 'reading_a_g' in note:
        a, b = note['reading_a_g'], note['reading_b_g']
        interval = [a[0] - b[1], a[1] - b[0]]
    if 'difference_g' in note:
        diff = note['difference_g']
        interval = diff if interval is None else [max(interval[0], diff[0]), min(interval[1], diff[1])]
    hull.add_difference(note['scale_a'], note['scale_b'], interval[0], interval[1])


def _build_hull(scales, bins, weighings, active_notes):
    domains = {scale: [-MAX_BIAS, MAX_BIAS] for scale in scales}
    for bin_id, row in bins.items():
        if row['kind'] == 'main':
            domains[f'stock:{bin_id}'] = [0, row['capacity_g']]
    hull = Hull(domains)
    for note in active_notes:
        _note_constraints(note, hull)
    for weighing in weighings:
        stock = f"stock:{weighing['bin']}"
        # stock + bias = reading
        hull.add_sum(stock, weighing['scale'], weighing['reading_g'], weighing['reading_g'])
    return hull


def solve_calibration(scales, bins, weighings, notes):
    """Return feasible cases, aggregated hulls, ranges and whole-shift witnesses."""
    note_ids = [note['note'] for note in notes]
    candidates = [None] + note_ids
    cases = {}
    priority = list(scales) + [f'stock:{bin_id}' for bin_id, row in bins.items() if row['kind'] == 'main']
    for dropped in candidates:
        active = [note for note in notes if note['note'] != dropped]
        hull = _build_hull(scales, bins, weighings, active)
        if not hull.propagate():
            continue
        assignment = hull.witness(priority)
        if assignment is None:
            continue
        cases[dropped] = {'hull': hull.domains, 'witness': assignment, 'dropped_note': dropped}
    if not cases:
        return {'feasible': False, 'cases': [], 'scale_hulls': {}, 'bin_ranges': {},
                'droppable_notes': [], 'required_notes': note_ids}
    full_feasible = None in cases
    droppable = sorted(note_id for note_id in note_ids if note_id in cases)
    required = [] if full_feasible else droppable

    def preferred_cases(target):
        """Prefer a witness that keeps every note; fall back to one exclusion."""
        if full_feasible:
            yield cases[None]
        for note_id in droppable:
            yield cases[note_id]

    scale_hulls = {}
    for scale in scales:
        low_case = min(preferred_cases(None), key=lambda case: case['hull'][scale][0])
        high_case = max(preferred_cases(None), key=lambda case: case['hull'][scale][1])
        scale_hulls[scale] = {
            'min_bias_g': low_case['hull'][scale][0], 'max_bias_g': high_case['hull'][scale][1],
            'witness_min': {'dropped_note': low_case['dropped_note'], 'assignment': low_case['witness']},
            'witness_max': {'dropped_note': high_case['dropped_note'], 'assignment': high_case['witness']},
        }
    bin_ranges = {}
    for bin_id, row in bins.items():
        if row['kind'] == 'spare':
            bin_ranges[bin_id] = {'min_stock_g': 0, 'max_stock_g': 0, 'pinned': True,
                                  'witness_min': None, 'witness_max': None}
            continue
        name = f'stock:{bin_id}'
        low_case = min(preferred_cases(None), key=lambda case: case['hull'][name][0])
        high_case = max(preferred_cases(None), key=lambda case: case['hull'][name][1])
        low, high = low_case['hull'][name][0], high_case['hull'][name][1]
        bin_ranges[bin_id] = {
            'min_stock_g': low, 'max_stock_g': high, 'pinned': low == high,
            'witness_min': {'dropped_note': low_case['dropped_note'], 'assignment': low_case['witness']},
            'witness_max': {'dropped_note': high_case['dropped_note'], 'assignment': high_case['witness']},
        }
    full_hull = {name: list(span) for name, span in cases[None]['hull'].items()} if full_feasible else None
    return {'feasible': True, 'cases': sorted(note_id for note_id in cases if note_id is not None),
            'all_notes_consistent': full_feasible, 'full_case_hull': full_hull,
            'scale_hulls': scale_hulls, 'bin_ranges': bin_ranges,
            'droppable_notes': droppable, 'required_notes': required}


# ---------------------------------------------------------------------------
# Ticket planning: conservative packing with a Pareto frontier
# ---------------------------------------------------------------------------

def _eligible(bin_row, clay):
    return bin_row['condition'] == 'usable' and clay in bin_row['clays']


def _prune(outcomes):
    result = set()
    for candidate in outcomes:
        if not any(other[0] <= candidate[0] and other[1] <= candidate[1] and other != candidate
                   for other in outcomes):
            result.add(candidate)
    return result


def plan_arrangement(bins, tickets, bin_ranges, unloaded, borrowed):
    """Plan all pending tickets onto bins.

    ``tickets`` are non-unloaded tickets in deterministic order.  ``unloaded``
    and ``borrowed`` map bin ids to grams already dumped and the spare bins the
    shift has already committed for the whole shift.  For every spare-bin budget
    ``k`` (zero new spares upward), a branch-and-bound search finds the minimum
    number of returned tickets; the scans yield the Pareto frontier of
    ``(returns, new borrows)``.  Symmetric bins share one search branch and the
    memo keys use canonical free-space vectors, keeping the depth-12 search small.
    """
    bin_ids = sorted(bins)
    spares = {bin_id for bin_id in bin_ids if bins[bin_id]['kind'] == 'spare'}
    pre_borrowed = set(borrowed)
    initial_free = {}
    for bin_id in bin_ids:
        capacity = bins[bin_id]['capacity_g']
        opening_max = bin_ranges[bin_id]['max_stock_g']
        initial_free[bin_id] = capacity - opening_max - unloaded.get(bin_id, 0)
        if initial_free[bin_id] < 0:
            raise ServiceError(409, 'bin_over_capacity', f'Bin {bin_id} already exceeds its capacity')
    eligibility = [{bin_id for bin_id in bin_ids if _eligible(bins[bin_id], ticket['clay'])}
                   for ticket in tickets]

    # Static interchangeability group: same kind/capacity/opening free space
    # and the same per-ticket eligibility profile.
    profiles = {}
    for bin_id in bin_ids:
        profile = (bins[bin_id]['kind'], bins[bin_id]['capacity_g'], initial_free[bin_id],
                   tuple(index for index, members in enumerate(eligibility) if bin_id in members))
        profiles.setdefault(profile, []).append(bin_id)
    profile_of = {bin_id: profile for profile, members in profiles.items() for bin_id in members}
    ordered_profiles = sorted(profiles)

    def canonical(free, touched):
        parts = []
        for profile in ordered_profiles:
            members = profiles[profile]
            # A spare's touched state changes its future borrowing cost, so the
            # free-space value is paired with whether that bin is already used.
            values = tuple(sorted((free[b], b in touched) for b in members))
            parts.append((profile, values))
        return tuple(parts)

    def greedy_incumbent():
        """First-fit placement (main bins first) seeds branch-and-bound."""
        free = dict(initial_free)
        touched = set(pre_borrowed)
        assignment = {}
        returns = 0
        for index, ticket in enumerate(tickets):
            weight = ticket['weight_g']
            options = sorted((b for b in eligibility[index] if free[b] >= weight),
                             key=lambda b: (b in spares, free[b]))
            if not options:
                returns += 1
                continue
            chosen = options[0]
            if chosen in spares and chosen not in touched:
                touched.add(chosen)
            free[chosen] -= weight
            assignment[ticket['ticket']] = chosen
        return returns, assignment, len(touched - pre_borrowed)

    new_spare_total = len(spares - pre_borrowed)

    def solve():
        """One branch-and-bound traversal returns minimum returns per spare budget."""
        memo = {}
        free = dict(initial_free)
        assignment = {}
        # best[b] = minimum returns achievable while newly borrowing b spare bins.
        best = [len(tickets) + 1] * (new_spare_total + 1)
        best_assignment = {}

        def lower_bound(from_index, touched):
            return sum(1 for index in range(from_index, len(tickets))
                       if not any(free[b] >= tickets[index]['weight_g']
                                  for b in eligibility[index]
                                  if not (b in spares and b not in touched)))

        def dfs(index, touched, returns):
            borrows = len(touched - pre_borrowed)
            # Identical free space at a different borrow count is a distinct
            # state, since future spare capacity and the objective differ.
            key = (index, canonical(free, touched), borrows)
            previous = memo.get(key)
            if previous is not None and previous <= returns:
                return
            memo[key] = returns
            # Compare only against the best result at the same borrow count.
            if returns >= best[borrows]:
                return
            if returns + lower_bound(index, touched) >= best[borrows]:
                return
            if index == len(tickets):
                best[borrows] = returns
                best_assignment[borrows] = dict(assignment)
                return
            ticket = tickets[index]
            weight = ticket['weight_g']
            seen_symmetry = set()
            options = []
            for bin_id in eligibility[index]:
                if free[bin_id] < weight:
                    continue
                symmetry = (profile_of[bin_id], free[bin_id], bin_id in touched)
                if symmetry in seen_symmetry:
                    continue
                seen_symmetry.add(symmetry)
                options.append(bin_id)
            # Main bins before spares, best-fit first so a strong incumbent appears early.
            options.sort(key=lambda bin_id: (bin_id in spares, free[bin_id]))
            for bin_id in options:
                newly_touched = touched
                if bin_id in spares and bin_id not in touched:
                    newly_touched = touched | {bin_id}
                free[bin_id] -= weight
                assignment[ticket['ticket']] = bin_id
                dfs(index + 1, newly_touched, returns)
                del assignment[ticket['ticket']]
                free[bin_id] += weight
            dfs(index + 1, touched, returns + 1)

        # Greedy first-fit gives an initial incumbent at every budget it reaches.
        greedy_returns, greedy_assignment, greedy_borrows = greedy_incumbent()
        for budget in range(greedy_borrows, new_spare_total + 1):
            best[budget] = greedy_returns
            best_assignment[budget] = dict(greedy_assignment)
        dfs(0, set(pre_borrowed), 0)
        return best, best_assignment

    best, best_assignment = solve()
    scans = [(returns, budget) for budget, returns in enumerate(best) if returns <= len(tickets)]
    frontier_set = _prune(set(scans))
    frontier = sorted(frontier_set)
    no_borrow = min((returns for returns, borrows in frontier if borrows == 0), default=None)
    zero_return_borrows = min((borrows for returns, borrows in frontier if returns == 0), default=None)
    # Never borrow when main bins can absorb the same tickets: enact the k=0 plan.
    enacted_target = (no_borrow, 0)
    enacted_assignment = best_assignment[0]
    return {'frontier': [{'returns': returns, 'borrows': borrows} for returns, borrows in frontier],
            'plans': {enacted_target: enacted_assignment}, 'enacted_target': enacted_target,
            'min_returns_without_borrow': no_borrow,
            'zero_return_min_borrows': zero_return_borrows,
            'zero_return_feasible': zero_return_borrows is not None,
            'initial_free_g': initial_free}


def _bin_view(bin_id, bins, ranges, tickets, assignment, unloaded, borrowed):
    row = bins[bin_id]
    pending = [ticket for ticket in tickets if assignment.get(ticket['ticket']) == bin_id]
    pending_g = sum(ticket['weight_g'] for ticket in pending)
    unloaded_g = unloaded.get(bin_id, 0)
    opening_min = ranges[bin_id]['min_stock_g']
    opening_max = ranges[bin_id]['max_stock_g']
    committed = unloaded_g + pending_g
    # Possible remaining stock after every planned load is itself a range.
    remaining_min = max(0, opening_min - committed)
    remaining_max = max(0, opening_max - committed)
    occupied_conservative = opening_max + committed
    return {'bin': bin_id, 'kind': row['kind'], 'area': row['area'], 'condition': row['condition'],
            'clays': row['clays'], 'capacity_g': row['capacity_g'], 'borrowed': bin_id in borrowed,
            'opening_min_g': opening_min, 'opening_max_g': opening_max, 'pinned': ranges[bin_id]['pinned'],
            'unloaded_g': unloaded_g, 'pending_g': pending_g, 'occupied_g': occupied_conservative,
            'remaining_min_g': remaining_min, 'remaining_max_g': remaining_max,
            'witness_min': ranges[bin_id]['witness_min'], 'witness_max': ranges[bin_id]['witness_max'],
            'pending_tickets': sorted(ticket['ticket'] for ticket in pending)}


# ---------------------------------------------------------------------------
# Persistence and workflow actions
# ---------------------------------------------------------------------------

def configure(db):
    db.execute('''CREATE TABLE IF NOT EXISTS reclaim_shift(
        shift_id TEXT PRIMARY KEY, area TEXT NOT NULL, body TEXT NOT NULL,
        suspended INTEGER NOT NULL CHECK(suspended IN (0,1)),
        suspended_reason TEXT, arrangement_version INTEGER NOT NULL DEFAULT 0
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS calibration_note(
        shift_id TEXT NOT NULL REFERENCES reclaim_shift(shift_id),
        note_id TEXT NOT NULL, version INTEGER NOT NULL,
        body TEXT NOT NULL, active INTEGER NOT NULL CHECK(active IN (0,1)),
        PRIMARY KEY(shift_id,note_id,version)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS reclaim_ticket(
        shift_id TEXT NOT NULL REFERENCES reclaim_shift(shift_id),
        ticket_id TEXT NOT NULL, clay TEXT NOT NULL, weight_g INTEGER NOT NULL,
        requested_bin TEXT NOT NULL, status TEXT NOT NULL, assigned_bin TEXT,
        arrangement_version INTEGER NOT NULL, history TEXT NOT NULL,
        PRIMARY KEY(shift_id,ticket_id)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS unload_record(
        shift_id TEXT NOT NULL, ticket_id TEXT NOT NULL,
        bin_id TEXT NOT NULL, weight_g INTEGER NOT NULL, basis TEXT NOT NULL, at INTEGER NOT NULL,
        PRIMARY KEY(shift_id,ticket_id)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS shift_arrangement(
        shift_id TEXT NOT NULL REFERENCES reclaim_shift(shift_id),
        version INTEGER NOT NULL, reason TEXT NOT NULL, body TEXT NOT NULL,
        PRIMARY KEY(shift_id,version)
    )''')


def _load_shift(db, shift_id):
    row = db.execute('SELECT * FROM reclaim_shift WHERE shift_id=?', (shift_id,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_shift', 'Open the shift before using it')
    return row, json.loads(row['body'])


def _active_notes(db, shift_id):
    rows = db.execute('''SELECT body FROM calibration_note WHERE shift_id=? AND active=1
        ORDER BY note_id''', (shift_id,)).fetchall()
    return [json.loads(row['body']) for row in rows]


def _tickets(db, shift_id):
    # rowid preserves registration order, which matters for deterministic planning.
    rows = db.execute('SELECT * FROM reclaim_ticket WHERE shift_id=? ORDER BY rowid', (shift_id,)).fetchall()
    return [dict(row) for row in rows]


def _unloaded(db, shift_id):
    rows = db.execute('SELECT bin_id, weight_g FROM unload_record WHERE shift_id=?', (shift_id,)).fetchall()
    totals = {}
    for row in rows:
        totals[row['bin_id']] = totals.get(row['bin_id'], 0) + row['weight_g']
    return totals


def _persist_arrangement(db, shift_id, version, reason, body):
    db.execute('INSERT INTO shift_arrangement(shift_id,version,reason,body) VALUES(?,?,?,?)',
               (shift_id, version, reason, encode(body)))
    db.execute('UPDATE reclaim_shift SET arrangement_version=? WHERE shift_id=?', (version, shift_id))


def _replan(db, shift_id, reason):
    _, state = _load_shift(db, shift_id)
    notes = _active_notes(db, shift_id)
    solution = solve_calibration(state['scales'], state['bins'], state['opening_weighings'], notes)
    suspended = not solution['feasible']
    db.execute('UPDATE reclaim_shift SET suspended=?, suspended_reason=? WHERE shift_id=?',
               (int(suspended), 'calibration_notes_inconsistent' if suspended else None, shift_id))
    if suspended:
        return {'suspended': True, 'calibration': solution}
    ticket_rows = _tickets(db, shift_id)
    pending = [{'ticket': row['ticket_id'], 'clay': row['clay'], 'weight_g': row['weight_g']}
               for row in ticket_rows if row['status'] != 'unloaded']
    unloaded = _unloaded(db, shift_id)
    borrowed = set(state['borrowed_bins'])
    plan = plan_arrangement(state['bins'], pending, solution['bin_ranges'], unloaded, borrowed)
    assignment = plan['plans'][plan['enacted_target']]
    histories = {}
    ticket_view = []
    for ticket_row in ticket_rows:
        if ticket_row['status'] == 'unloaded':
            ticket_view.append({'ticket': ticket_row['ticket_id'], 'status': 'unloaded',
                                'assigned_bin': ticket_row['assigned_bin'], 'weight_g': ticket_row['weight_g'],
                                'clay': ticket_row['clay'], 'requested_bin': ticket_row['requested_bin']})
            continue
        destination = assignment.get(ticket_row['ticket_id'])
        status = 'issued' if destination is not None else 'returned'
        history = json.loads(ticket_row['history'])
        if history[-1]['status'] != status or history[-1].get('assigned_bin') != destination:
            history.append({'status': status, 'assigned_bin': destination, 'reason': reason})
        histories[ticket_row['ticket_id']] = history
        ticket_view.append({'ticket': ticket_row['ticket_id'], 'status': status, 'assigned_bin': destination,
                            'weight_g': ticket_row['weight_g'], 'clay': ticket_row['clay'],
                            'requested_bin': ticket_row['requested_bin']})
    newly_borrowed = {bin_id for bin_id in borrowed | set(assignment.values())
                      if state['bins'][bin_id]['kind'] == 'spare'}
    if newly_borrowed != borrowed:
        state['borrowed_bins'] = sorted(newly_borrowed)
        db.execute('UPDATE reclaim_shift SET body=? WHERE shift_id=?', (encode(state), shift_id))
    version = db.execute('SELECT coalesce(max(version),0) FROM shift_arrangement WHERE shift_id=?',
                         (shift_id,)).fetchone()[0] + 1
    bin_view = {bin_id: _bin_view(bin_id, state['bins'], solution['bin_ranges'], pending, assignment,
                                  unloaded, newly_borrowed)
                for bin_id in sorted(state['bins'])}
    body = {'version': version, 'reason': reason, 'suspended': False,
            'calibration': {'all_notes_consistent': solution['all_notes_consistent'],
                            'droppable_notes': solution['droppable_notes'],
                            'required_notes': solution['required_notes'],
                            'scale_hulls': solution['scale_hulls'],
                            'full_case_hull': solution['full_case_hull']},
            'metrics': {'min_returns_without_borrow': plan['min_returns_without_borrow'],
                        'zero_return_min_borrows': plan['zero_return_min_borrows'],
                        'zero_return_feasible': plan['zero_return_feasible'],
                        'frontier': plan['frontier']},
            'tickets': ticket_view, 'bins': bin_view}
    _persist_arrangement(db, shift_id, version, reason, body)
    for ticket_id, history in histories.items():
        destination = next(item['assigned_bin'] for item in ticket_view if item['ticket'] == ticket_id)
        status = next(item['status'] for item in ticket_view if item['ticket'] == ticket_id)
        db.execute('''UPDATE reclaim_ticket SET status=?, assigned_bin=?, arrangement_version=?, history=?
            WHERE shift_id=? AND ticket_id=?''',
                   (status, destination, version, encode(history), shift_id, ticket_id))
    return {'suspended': False, 'arrangement_version': version, 'arrangement': body}


def open_shift(db, data):
    shift_id = identifier(data['shift'], 'shift')
    if db.execute('SELECT 1 FROM reclaim_shift WHERE shift_id=?', (shift_id,)).fetchone():
        raise ServiceError(409, 'shift_exists', 'This shift is already open')
    area = identifier(data['area'], 'area')
    scales = _scales(data)
    bins = _bins(data, area)
    weighings = _weighings(data, scales, bins)
    notes = _notes(data, scales)
    state = {'scales': scales, 'area': area, 'bins': bins, 'opening_weighings': weighings,
             'borrowed_bins': []}
    db.execute('''INSERT INTO reclaim_shift(shift_id,area,body,suspended,suspended_reason,arrangement_version)
        VALUES(?,?,?,0,NULL,0)''', (shift_id, area, encode(state)))
    for position, note in enumerate(notes, 1):
        db.execute('INSERT INTO calibration_note(shift_id,note_id,version,body,active) VALUES(?,?,?,?,1)',
                   (shift_id, note['note'], position, encode(note)))
    outcome = _replan(db, shift_id, 'shift-open')
    if outcome['suspended']:
        return {'shift': shift_id, 'suspended': True, 'calibration': outcome['calibration']}
    return {'shift': shift_id, 'suspended': False, 'arrangement_version': outcome['arrangement_version'],
            'arrangement': outcome['arrangement']}


def register_ticket(db, data):
    shift_id = identifier(data['shift'], 'shift')
    row, state = _load_shift(db, shift_id)
    if row['suspended']:
        raise ServiceError(409, 'shift_suspended', 'Ticketing is suspended until calibration is repaired')
    ticket_id = identifier(data['ticket'], 'ticket')
    if db.execute('SELECT 1 FROM reclaim_ticket WHERE shift_id=? AND ticket_id=?',
                  (shift_id, ticket_id)).fetchone():
        raise ServiceError(409, 'ticket_exists', 'This ticket identifier is already registered')
    count = db.execute('SELECT count(*) FROM reclaim_ticket WHERE shift_id=?', (shift_id,)).fetchone()[0]
    if count >= MAX_TICKETS:
        raise ServiceError(409, 'shift_full', f'A shift accepts at most {MAX_TICKETS} vehicles')
    clay = identifier(data['clay_body'], 'clay_body')
    weight = integer(data['weight_g'], 'weight_g', 1, BIN_CAPACITY)
    requested = identifier(data['requested_bin'], 'requested_bin')
    if requested not in state['bins']:
        raise ValueError(f'requested bin {requested} is not registered for this shift')
    if not _eligible(state['bins'][requested], clay):
        raise ValueError(f'bin {requested} cannot accept clay {clay} given its condition or clay list')
    at = integer(data['at'], 'at')
    db.execute('''INSERT INTO reclaim_ticket(shift_id,ticket_id,clay,weight_g,requested_bin,status,
        assigned_bin,arrangement_version,history) VALUES(?,?,?,?,?,'issued',NULL,0,?)''',
               (shift_id, ticket_id, clay, weight, requested,
                encode([{'status': 'registered', 'assigned_bin': None, 'reason': 'ticket-register', 'at': at}])))
    outcome = _replan(db, shift_id, 'ticket-register')
    if outcome['suspended']:
        raise ServiceError(409, 'shift_suspended', 'Ticketing is suspended until calibration is repaired')
    arrangement = outcome['arrangement']
    ticket = next(item for item in arrangement['tickets'] if item['ticket'] == ticket_id)
    return {'shift': shift_id, 'ticket': ticket_id, 'status': ticket['status'],
            'assigned_bin': ticket['assigned_bin'], 'arrangement_version': outcome['arrangement_version'],
            'metrics': arrangement['metrics']}


def correct_note(db, data):
    shift_id = identifier(data['shift'], 'shift')
    _, state = _load_shift(db, shift_id)
    note_id = identifier(data['note'], 'note')
    existing = db.execute('''SELECT max(version) AS version FROM calibration_note
        WHERE shift_id=? AND note_id=?''', (shift_id, note_id)).fetchone()
    if existing['version'] is None:
        raise ServiceError(404, 'unknown_note', 'Corrections must reuse a registered note number')
    revised = _note(data, state['scales'], existing['version'] + 1)
    if revised['note'] != note_id:
        raise ValueError('A correction must keep the original note number')
    db.execute('UPDATE calibration_note SET active=0 WHERE shift_id=? AND note_id=? AND active=1',
               (shift_id, note_id))
    db.execute('INSERT INTO calibration_note(shift_id,note_id,version,body,active) VALUES(?,?,?,?,1)',
               (shift_id, note_id, existing['version'] + 1, encode(revised)))
    outcome = _replan(db, shift_id, 'note-correction')
    if outcome['suspended']:
        return {'shift': shift_id, 'note': note_id, 'suspended': True,
                'calibration': outcome['calibration']}
    arrangement = outcome['arrangement']
    return {'shift': shift_id, 'note': note_id, 'suspended': False,
            'arrangement_version': outcome['arrangement_version'], 'metrics': arrangement['metrics'],
            'tickets': arrangement['tickets']}


def unload_truck(db, data):
    shift_id = identifier(data['shift'], 'shift')
    row, _ = _load_shift(db, shift_id)
    if row['suspended']:
        raise ServiceError(409, 'shift_suspended', 'Unloading is blocked while calibration is unreliable')
    ticket_id = identifier(data['ticket'], 'ticket')
    ticket = db.execute('SELECT * FROM reclaim_ticket WHERE shift_id=? AND ticket_id=?',
                        (shift_id, ticket_id)).fetchone()
    if ticket is None:
        raise ServiceError(404, 'unknown_ticket', 'The ticket does not exist')
    if ticket['status'] == 'unloaded':
        raise ServiceError(409, 'already_unloaded', 'This ticket has already been dumped once')
    if ticket['status'] == 'returned':
        raise ServiceError(409, 'ticket_returned', 'A returned ticket cannot be dumped')
    arrangement_row = db.execute('''SELECT body FROM shift_arrangement WHERE shift_id=? AND version=?''',
                                 (shift_id, ticket['arrangement_version'])).fetchone()
    arrangement = json.loads(arrangement_row['body'])
    destination = ticket['assigned_bin']
    if destination is None:
        raise ServiceError(409, 'ticket_returned', 'The ticket currently has no assigned bin')
    if 'bin' in data and identifier(data['bin'], 'bin') != destination:
        raise ServiceError(409, 'bin_reassigned',
                           f'Ticket now goes to {destination}, not the bin on the old ticket')
    at = integer(data['at'], 'at')
    bin_view = arrangement['bins'][destination]
    basis = {'arrangement_version': ticket['arrangement_version'], 'bin': destination,
             'weight_g': ticket['weight_g'], 'opening_range_g': [bin_view['opening_min_g'],
                                                                 bin_view['opening_max_g']],
             'occupied_g_before': bin_view['occupied_g'] - bin_view['pending_g'],
             'witness_max': bin_view['witness_max']}
    db.execute('INSERT INTO unload_record(shift_id,ticket_id,bin_id,weight_g,basis,at) VALUES(?,?,?,?,?,?)',
               (shift_id, ticket_id, destination, ticket['weight_g'], encode(basis), at))
    history = json.loads(ticket['history'])
    history.append({'status': 'unloaded', 'assigned_bin': destination, 'reason': 'truck-unload', 'at': at})
    db.execute('''UPDATE reclaim_ticket SET status='unloaded', arrangement_version=?, history=?
        WHERE shift_id=? AND ticket_id=?''',
               (ticket['arrangement_version'], encode(history), shift_id, ticket_id))
    outcome = _replan(db, shift_id, 'truck-unload')
    return {'shift': shift_id, 'ticket': ticket_id, 'status': 'unloaded', 'bin': destination,
            'weight_g': ticket['weight_g'], 'basis': basis,
            'arrangement_version': outcome['arrangement_version']}


def read_ticket(db, data):
    shift_id = identifier(data['shift'], 'shift')
    _, _ = _load_shift(db, shift_id)
    ticket_id = identifier(data['ticket'], 'ticket')
    ticket = db.execute('SELECT * FROM reclaim_ticket WHERE shift_id=? AND ticket_id=?',
                        (shift_id, ticket_id)).fetchone()
    if ticket is None:
        raise ServiceError(404, 'unknown_ticket', 'The ticket does not exist')
    arrangement_row = db.execute('''SELECT body FROM shift_arrangement WHERE shift_id=? AND version=?''',
                                 (shift_id, ticket['arrangement_version'])).fetchone()
    arrangement = json.loads(arrangement_row['body']) if arrangement_row else None
    result = {'shift': shift_id, 'ticket': ticket_id, 'status': ticket['status'],
              'assigned_bin': ticket['assigned_bin'], 'clay': ticket['clay'],
              'weight_g': ticket['weight_g'], 'requested_bin': ticket['requested_bin'],
              'arrangement_version': ticket['arrangement_version']}
    if ticket['status'] == 'unloaded':
        record = db.execute('''SELECT bin_id,weight_g,basis,at FROM unload_record
            WHERE shift_id=? AND ticket_id=?''', (shift_id, ticket_id)).fetchone()
        result['unload'] = {'bin': record['bin_id'], 'weight_g': record['weight_g'], 'at': record['at'],
                            'basis': json.loads(record['basis'])}
    if arrangement is not None:
        bin_id = ticket['assigned_bin']
        result['bin_state'] = arrangement['bins'][bin_id] if bin_id else None
        result['metrics'] = arrangement['metrics']
    return result


def read_plan(db, data):
    shift_id = identifier(data['shift'], 'shift')
    row, _ = _load_shift(db, shift_id)
    response = {'shift': shift_id, 'suspended': bool(row['suspended']),
                'suspended_reason': row['suspended_reason'],
                'arrangement_version': row['arrangement_version']}
    arrangement_row = db.execute('''SELECT body,reason FROM shift_arrangement WHERE shift_id=? AND version=?''',
                                 (shift_id, row['arrangement_version'])).fetchone()
    if arrangement_row is not None:
        response['reason'] = arrangement_row['reason']
        response['arrangement'] = json.loads(arrangement_row['body'])
    return response


ACTIONS = {
    'open-reclaim-shift': open_shift,
    'register-unload-ticket': register_ticket,
    'correct-calibration-note': correct_note,
    'unload-truck': unload_truck,
    'read-ticket': read_ticket,
    'read-shift-plan': read_plan,
}

REPLAY_ACTIONS = {'open-reclaim-shift', 'register-unload-ticket', 'correct-calibration-note', 'unload-truck'}
