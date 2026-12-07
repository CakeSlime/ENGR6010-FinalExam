"""DreamerV3 scenes with local frozen evidence and educational demonstrations."""

import json
import math
from functools import lru_cache, wraps
from pathlib import Path

from ui import ROOT, Scene


EVIDENCE = ROOT / 'submission/evidence/q1'
SOURCES = ROOT / 'submission/videos/sources'
DEMONSTRATIONS = ROOT / 'submission/demonstrations/q1'
HORIZONS = (1, 5, 15)
CLASSES = ('All rays', 'Obstacle returns', 'Maximum range')
TRIALS = (1302, 1300, 1304)
OBS_COLOR = 'navy'
BASE_COLOR = 'blue'
SEL_COLOR = 'teal'
PERSIST_COLOR = 'amber'
AMBER_BRIGHT = '#966019'
AIR_BLUE = '#c2dbea'
FAINT = '#e9f2f5'


@lru_cache(maxsize=None)
def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def load_scan_pair():
    baseline, selected = (read_json(SOURCES / f'q1_{kind}_scan.json')
                          for kind in ('baseline', 'selected'))
    for key in ('recording', 'context_t', 'current_m', 'measured_future_m', 'horizons_steps'):
        if baseline[key] != selected[key]:
            raise ValueError(f'Mismatched forecast evidence: {key}')
    for scan in (baseline, selected):
        if tuple(scan['horizons_steps']) != HORIZONS:
            raise ValueError('Unexpected forecast horizons')
        if any(len(scan[key]) != 3 for key in ('predicted_future_m', 'measured_future_m', 'scores')):
            raise ValueError('Every forecast horizon needs a comparison')
        samples = [scan['current_m'], scan['reconstructed_m'],
                   *scan['measured_future_m'], *scan['predicted_future_m']]
        if not all(len(sample) == 36 and all(math.isfinite(v) for v in sample) for sample in samples):
            raise ValueError('Expected 36 finite LiDAR readings in each scan')
    return baseline, selected


@lru_cache(maxsize=len(TRIALS))
def load_trace(seed):
    path = EVIDENCE / f'selected_trace_nominal_{seed}_red.jsonl'
    rows = tuple(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
    if not rows or any(i != row['step'] for i, row in enumerate(rows, 1)):
        raise ValueError('Expected contiguous navigation decisions')
    return rows


def with_evidence(draw):
    @wraps(draw)
    def render(canvas, state, seconds):
        try:
            draw(canvas, state, seconds)
        except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
            canvas.panel((96, 265, 1824, 550))
            canvas.text(140, 313, 'Local evidence unavailable', 52, 'navy', True)
            canvas.text(140, 397, str(error), 28, 'muted', max_width=1580)
            canvas.text(140, 470, 'Restore the submission evidence folders and relaunch.', 24, 'muted')
    return render


def set_value(name, value):
    def choose(state):
        state.values[name] = value
    return choose


def switch(name):
    def toggle(state):
        state.values[name] = not state.values.get(name, False)
    return toggle


def shift_input(amount):
    def shift(state):
        current = state.values.get('symlog_x', 3)
        state.values['symlog_x'] = min(1000, max(-1000, current * 2 if current * amount > 0
                                                  else current + amount * max(3, abs(current) / 2)))
    return shift


def symlog(value):
    return math.copysign(math.log1p(abs(value)), value)


def twohot(value, left, right):
    if not left <= value <= right or left == right:
        raise ValueError('Expected a value between two distinct ordered bins')
    return (right - value) / (right - left), (value - left) / (right - left)


def caption(c, x, y, label, width=None):
    c.text(x, y, label, 21, 'muted', max_width=width)


def arrow(c, p, q, color='blue', width=4):
    angle = math.atan2(q[1] - p[1], q[0] - p[0])
    c.line(p, q, color, width)
    for turn in (-0.52, 0.52):
        end = q[0] - 14 * math.cos(angle + turn), q[1] - 14 * math.sin(angle + turn)
        c.line(q, end, color, width)


def heading(c, x, y, title, note=None):
    c.text(x, y, title, 32, 'navy', True)
    if note:
        caption(c, x, y + 46, note)


def box(c, x, y, w, h, title, note, fill='soft'):
    c.panel((x, y, x + w, y + h), fill=fill)
    c.text(x + 18, y + 16, title, 25, 'navy', True, max_width=w - 36)
    if note:
        c.text(x + 18, y + 54, note, 19, 'muted', max_width=w - 36, spacing=4)


def legend(c, x, y, entries, spacing):
    for name, color in entries:
        c.circle(x + 8, y + 10, 7, color)
        c.text(x + 25, y, name, 20, 'ink')
        x += spacing


def polar_xy(cx, cy, scale, angle, value):
    return cx + scale * value * math.cos(angle), cy - scale * value * math.sin(angle)


def polar_grid(c, cx, cy, scale, max_range):
    for index in range(12):
        tip = polar_xy(cx, cy, scale, math.tau * index / 12, max_range)
        c.line((cx, cy), tip, 'rule', 2)
    for meters in range(1, math.floor(max_range) + 1):
        c.circle(cx, cy, scale * meters, outline='rule', width=2)
        c.text(cx + 7, cy - scale * meters + 3, f'{meters} m', 18, 'muted')
    c.text(cx + scale * max_range + 13, cy - 10, '0° / front', 18, 'muted')
    c.text(cx - 22, cy - scale * max_range - 31, '90°', 18, 'muted')


def polar_series(c, cx, cy, scale, readings, color, size=3):
    points = [polar_xy(cx, cy, scale, math.tau * i / 36, v) for i, v in enumerate(readings)]
    c.path([*points, points[0]], color, 3)
    for x, y in points:
        c.circle(x, y, size, color)


@with_evidence
def draw_sensors(c, s, t):
    scan, _ = load_scan_pair()
    mode = s.values.get('sensors', 'all')
    c.panel((96, 261, 945, 949))
    heading(c, 129, 287, '36 horizontal LiDAR rays', 'Recorded simulator scan · layout 1300 · decision 7')
    cx, cy, scale = 508, 617, 55
    polar_grid(c, cx, cy, scale, 4)
    readings = scan['current_m']
    count = min(36, int(t * 43) + 4)
    for i, distance in enumerate(readings[:count]):
        if mode == 'hits' and distance >= 4:
            continue
        point = polar_xy(cx, cy, scale, math.tau * i / 36, distance)
        color = SEL_COLOR if distance < 4 else AIR_BLUE
        c.line((cx, cy), point, color, 4 if distance < 4 else 2)
        c.circle(*point, 7 if distance < 4 else 4, color)
    c.circle(cx, cy, 15, 'navy')
    c.path([(cx + 11, cy - 8), (cx + 22, cy), (cx + 11, cy + 8)], 'navy', 4)
    legend(c, 205, 859, [('Obstacle return', SEL_COLOR), ('4 m / no closer hit', AIR_BLUE)], 260)
    caption(c, 205, 903, 'Range divided by 4 m · 10° angular spacing · robot frame')
    c.panel((970, 261, 1824, 949))
    heading(c, 1003, 287, 'One observation, 43 values')
    rows = [('36', 'LiDAR ranges', 'Range / 4 m'), ('2', 'Relative waypoint', '(x, y) / 4 m'),
            ('3', 'Body velocities', 'Forward, lateral, yaw'), ('2', 'Previous native action', 'Forward fraction, signed yaw')]
    for i, (number, title, note) in enumerate(rows):
        y = 353 + 90 * i
        c.rect((1003, y, 1790, y + 72), 'soft', radius=14)
        c.text(1024, y + 11, number, 38, 'teal', True)
        c.text(1105, y + 12, title, 26, 'navy', True)
        c.text(1105, y + 41, note, 20, 'muted')
    c.line((1003, 730), (1790, 730), 'rule', 2)
    c.text(1003, 751, 'Two commands every 0.10 s', 27, 'navy', True)
    lines = ('Actor endpoints −1 / 0 / +1 → forward 0 / 0.11 / 0.22 m/s',
             'Yaw endpoints −1 / 0 / +1 → −0.45 / 0 / +0.45 rad/s') if mode == 'action' else (
                 'Forward speed: 0 to 0.22 m/s', 'Yaw rate: −0.45 to +0.45 rad/s')
    for y, line in zip((798, 841), lines):
        c.text(1003, y, line, 23, 'ink', max_width=780)
    caption(c, 1003, 903, 'A all rays   S obstacle returns   D executable action mapping')


def draw_rssm(c, s, t):
    mode = s.values.get('rssm', 'posterior')
    c.panel((96, 261, 1824, 949))
    heading(c, 131, 287, 'Recurrent state-space model', 'Illustrative state flow · dimensions from the pinned size1m configuration')
    nodes = [
        (135, 397, 258, 'Previous state', 'hₜ₋₁ and zₜ₋₁, plus aₜ₋₁', 'soft'),
        (440, 397, 302, 'Recurrent core', 'Deterministic memory hₜ · 512 units', 'soft'),
        (792, 397, 321, 'Categorical latent', 'Sample zₜ · 32 groups × 4 classes', 'soft'),
        (1164, 397, 591, 'Joint state (hₜ, zₜ)', 'Observation decoder, reward and continuation heads', FAINT),
    ]
    for x, y, w, title, note, fill in nodes:
        box(c, x, y, w, 116, title, note, fill)
    for i in range(3):
        x, y, w, *_ = nodes[i]
        end = nodes[i + 1][0] - 7
        arrow(c, (x + w + 8, 455), (end, 455), color='teal')
        amount = max(0, min(1, (t - i * .27) / .44))
        if 0 < amount < 1:
            c.circle(x + w + 8 + (end - x - w - 8) * amount, 455, 8, 'teal')
    box(c, 790, 538, 323, 113, 'Encoder', 'Current xₜ supplies evidence', FAINT if mode == 'posterior' else 'paper')
    if mode == 'posterior':
        arrow(c, (948, 537), (948, 516), 'teal')
    else:
        c.line((948, 537), (948, 516), 'rule', 3)
    chosen = (1, 3, 0, 2, 1, 0) if mode != 'prior' else (0, 3, 3, 2, 1, 2)
    c.text(1190, 554, 'Six of 32 groups shown', 25, 'navy', True)
    for group, selection in enumerate(chosen):
        for category in range(4):
            active = category == selection
            c.rect((1191 + 93 * group + 17 * category, 611, 1204 + 93 * group + 17 * category, 636),
                   'teal' if active else 'rule', radius=4)
    if mode == 'posterior':
        highlight = 'A  ·  Posterior q(zₜ | hₜ, xₜ)'
        body = 'The recurrent state summarizes history. The encoded sensor input updates the categorical distribution. One sample per group gives a compact combination of discrete features.'
    elif mode == 'prior':
        highlight = 'S  ·  Prior p(zₜ | hₜ)'
        body = 'During imagination the encoder receives no future sensor data. Memory and the action determine hₜ; the learned prior gives a distribution over plausible latent outcomes.'
    else:
        highlight = 'D  ·  KL divergence aligns prior and posterior'
        body = 'DreamerV3 updates the prior toward a stopped-gradient posterior and regularizes the posterior toward a stopped-gradient prior. Separate memory and categorical uncertainty can represent alternatives that a single Gaussian with one mode blends.'
    c.rect((131, 684, 1789, 889), fill='soft', radius=18)
    c.text(158, 712, highlight, 30, 'teal', True)
    c.text(158, 765, body, 29, 'ink', max_width=1560, spacing=7)
    caption(c, 131, 910, 'A posterior with a real observation   S prior during imagination   D KL and the Gaussian comparison')


def cycle_twohot(s):
    s.values['twohot_example'] = (s.values.get('twohot_example', 0) + 1) % 3


def draw_symlog(c, s, t):
    raw = s.values.get('symlog_x', 3)
    transformed = symlog(raw)
    c.panel((96, 261, 955, 949))
    c.panel((980, 261, 1824, 949))
    heading(c, 129, 287, 'Symlog compresses large magnitudes', 'symlog(x) = sign(x) · ln(1 + |x|)')
    left, right, middle, zero_y = 168, 895, 530, 540
    c.line((left, zero_y), (right, zero_y), 'rule', 3)
    c.line((middle, 381), (middle, 705), 'rule', 3)
    x_limit = max(10, math.ceil(abs(raw) / 10) * 10)
    y_limit = max(3, math.ceil(symlog(x_limit)))
    def map_point(x, y):
        return middle + x * 346 / x_limit, zero_y - y * 145 / y_limit
    x_values = [x_limit * i / 80 for i in range(-80, 81)]
    c.path([map_point(x, symlog(x)) for x in x_values], 'teal', 6)
    x, y = map_point(raw, transformed)
    c.line((x, zero_y), (x, y), 'amber', 3)
    c.circle(x, y, 10, 'amber', 'white', 2)
    c.text(173, 554, f'−{x_limit}', 19, 'muted')
    c.text(879, 554, f'+{x_limit}', 19, 'muted', anchor='rt')
    c.text(545, 380, f'+{y_limit}', 19, 'muted')
    c.text(545, 685, f'−{y_limit}', 19, 'muted')
    c.text(135, 736, f'x = {raw:+.2f}   →   symlog(x) = {transformed:+.3f}', 32, 'navy', True)
    c.text(135, 792, 'Compressing observation targets limits the influence of large raw values.', 24, 'ink', max_width=785)
    caption(c, 135, 908, 'A decrease input   S increase input')
    target, lower, upper = ((3, 2, 6), (-3, -6, -2), (5, 2, 6))[s.values.get('twohot_example', 0)]
    a, b = twohot(target, lower, upper)
    heading(c, 1013, 287, 'Two-hot reward and value targets', 'Educational example · local adjacent bin centers')
    start, end, bottom = 1164, 1636, 619
    c.line((1070, bottom), (1730, bottom), 'rule', 3)
    for value, weight, center, color in ((lower, a, start, 'blue'), (upper, b, end, 'teal')):
        height = 196 * weight
        c.rect((center - 55, bottom - height, center + 55, bottom), color, radius=8)
        c.text(center, bottom - height - 38, f'{weight:.2f}', 28, color, True, anchor='mt')
        c.text(center, bottom + 19, f'Bin {value:+d}', 24, 'navy', True, anchor='mt')
    marker_x = a * start + b * end
    c.circle(marker_x, bottom, 9, 'amber', 'white', 2)
    c.text(1016, 684, f'{a:.2f} × ({lower:+d})  +  {b:.2f} × ({upper:+d})  =  {target:+d}', 28, 'navy', True)
    c.text(1016, 743, '255 signed exponentially spaced bins in the pinned heads. Cross-entropy gives per-logit gradients p − target.', 24, 'ink', max_width=770)
    c.text(1016, 844, 'This mitigates large gradients; it does not bound the whole network.', 22, 'muted', max_width=770)
    caption(c, 1016, 908, 'D cycle adjacent-bin examples')


def draw_imagination(c, s, t):
    mode = s.values.get('imagination', 'rollout')
    c.panel((96, 261, 1824, 711))
    heading(c, 131, 288, '15 imagined transitions', 'Illustrative branches and spacing · no measured positions or calibrated uncertainty')
    n = min(15, max(1, int(3.3 * t) + 1))
    if mode == 'critic':
        n = 15
    baseline = []
    for step in range(16):
        x = 197 + 93 * step
        y = 510 - 35 * math.sin(step * .28)
        baseline.append((x, y))
    c.line((179, 627), (1647, 627), 'rule', 3)
    for step, (x, y) in enumerate(baseline):
        c.line((x, 621), (x, 634), 'rule', 2)
        if step in (0, 5, 10, 15):
            c.text(x, 642, str(step), 22, 'muted', anchor='mt')
    for branch in (-1, 1):
        points = [(x, y + branch * (step * .45 + step ** 1.8 * 0.52))
                  for step, (x, y) in enumerate(baseline[:n + 1])]
        c.path(points, 'blue' if mode == 'branches' else AIR_BLUE, 4 if mode == 'branches' else 3)
    c.path(baseline[:n + 1], 'teal', 7)
    for i, (x, y) in enumerate(baseline[:n + 1]):
        c.circle(x, y, 12 if i % 5 == 0 else 7, 'teal', 'white', 2)
    c.text(158, 422, 'Posterior start', 24, 'navy', True)
    c.text(1703, 486, 'V(s₁₅)', 29, 'teal' if n == 15 else 'muted', True, anchor='mt')
    if n == 15:
        arrow(c, baseline[15], (1665, 500), 'teal')
    c.panel((96, 733, 1824, 949))
    notes = {
        'rollout': ('Actor proposes each action', 'The prior rolls the latent state forward. Reward and continuation provide the training signal along the imagined path.'),
        'branches': ('Prediction errors can compound', 'Without a new observation, errors in each transition can affect later states. These stylized branches show why imagining an entire 1,000-step episode can be unreliable.'),
        'critic': ('Critic bootstraps beyond the short rollout', 'DreamerV3 builds λ-returns from predicted rewards, discount × continuation, and critic values. The last value estimates rewards after step 15.'),
    }
    title, body = notes[mode]
    c.text(131, 760, title, 33, 'navy', True)
    c.text(131, 820, body, 29, 'ink', max_width=1560)
    caption(c, 131, 911, 'A rollout   S show divergence   D show critic bootstrap')


@with_evidence
def draw_training(c, s, t):
    selection = read_json(EVIDENCE / 'selection.json')
    diagnostics = read_json(EVIDENCE / 'development_diagnostics.json')
    variants = list(dict.fromkeys(row['name'] for row in selection['candidates']))
    last = [max((row for row in selection['candidates'] if row['name'] == name),
                key=lambda row: row['stage']) for name in variants]
    selected = selection['selected']
    run = diagnostics[Path(selected['run']).name]
    c.panel((96, 261, 845, 949))
    heading(c, 128, 288, 'Replay and training', 'Selected model · frozen CPU run')
    tiles = [
        ('Scripted simulator seed', f"{run['expert_seed_episodes']} episodes · {run['expert_replay']['rows']:,} replay rows", 'soft'),
        ('Online learned exploration', f"{run['online_replay']['rows']:,} decisions · {100 * run['expert_fraction_of_final_replay']:.1f}% expert rows at end", FAINT),
        ('32-step samples', f"2 sequences per batch · {run['segment_checkpoint_reports']['20000']['updates']:,} optimizer updates", 'soft'),
    ]
    for i, (title, detail, fill) in enumerate(tiles):
        y = 367 + 129 * i
        box(c, 128, y, 683, 100, title, detail, fill)
        if i < len(tiles) - 1:
            arrow(c, (470, y + 103), (470, y + 124), 'teal')
    minutes = sum(run['training_process_durations_s']) / 60
    c.text(128, 780, f'{minutes:.2f} minutes · CPU training processes', 27, 'navy', True)
    c.text(128, 840, 'Seeded replay and randomized panel positions, yaw and starts. The exam slide’s 5,000-step random warmup and 64-step batches were examples.',
           24, 'ink', max_width=675)
    c.panel((870, 261, 1824, 949))
    heading(c, 903, 288, 'Matched development selection', 'Eight navigation trials per checkpoint · lower LiDAR MAE is better')
    columns = [(907, 'Variant'), (1298, 'Steps'), (1402, 'Arrivals'), (1516, 'Collisions'), (1638, 'Obstacle MAE')]
    for x, label in columns:
        c.text(x, 387, label, 21, 'muted', True)
    for i, row in enumerate(last):
        y = 426 + 70 * i
        chosen = row['name'] == selected['name']
        c.rect((900, y, 1796, y + 62), FAINT if chosen else 'soft', radius=10)
        values = (row['name'], f"{row['stage'] // 1000}k", f"{row['arrivals']}/{row['trials']}",
                  str(row['collisions']), f"{row['posterior']['obstacle_mae_m']:.3f} m")
        for (x, _), value in zip(columns, values):
            c.text(x, y + 17, value, 24, 'teal' if chosen else 'ink', chosen)
    c.line((903, 739), (1790, 739), 'rule', 2)
    c.text(903, 764, 'Obstacle-weighted LiDAR loss', 29, 'navy', True)
    c.text(903, 814, 'Measured returns below 4 m receive 3× the relative weight of maximum-range rays; per-scan weights retain mean 1.',
           25, 'ink', max_width=850)
    caption(c, 903, 911, 'Selection froze before collecting fresh evaluation outcomes.')


def forecast_arrays(horizon=None):
    baseline, selected = load_scan_pair()
    if horizon is None:
        return (baseline['current_m'], baseline['reconstructed_m'], selected['reconstructed_m'], None)
    i = HORIZONS.index(horizon)
    return (baseline['measured_future_m'][i], baseline['predicted_future_m'][i],
            selected['predicted_future_m'][i], baseline['current_m'])


def forecast_scores(horizon=None):
    metrics = read_json(EVIDENCE / 'fresh_metrics.json')
    if tuple(metrics['forecast_ray_order']) != ('all', 'obstacle', 'max_range'):
        raise ValueError('Unexpected MAE class order')
    if horizon is None:
        return (*[metrics[k]['posterior_mae_m'] for k in ('baseline', 'selected')], None)
    key = str(horizon)
    return (*[metrics[k]['forecast_mae_m'][key] for k in ('baseline', 'selected')],
            metrics['persistence_mae_m'][key])


def select_forecast(horizon):
    def choose(s):
        s.values['horizon'] = horizon
        s.values['posterior'] = False
    return choose


@with_evidence
def draw_forecast(c, s, t):
    scan, _ = load_scan_pair()
    horizon = None if s.values.get('posterior', False) else s.values.get('horizon', 5)
    obs, baseline, selected, persistence = forecast_arrays(horizon)
    scores = forecast_scores(horizon)
    topic = 'Current scan · posterior reconstruction' if horizon is None else f'{horizon}-step open-loop forecast · {horizon * .1:.1f} s ahead'
    c.panel((96, 261, 970, 949))
    heading(c, 128, 287, topic, f"Recorded layout 1300 · conditioning decision {scan['context_t']}")
    cx, cy, scale = 511, 615, 45
    polar_grid(c, cx, cy, scale, 5.0)
    if persistence is not None:
        polar_series(c, cx, cy, scale, persistence, PERSIST_COLOR, 4)
    polar_series(c, cx, cy, scale, baseline, BASE_COLOR)
    polar_series(c, cx, cy, scale, selected, SEL_COLOR)
    for i, value in enumerate(obs):
        x, y = polar_xy(cx, cy, scale, math.tau * i / 36, value)
        c.circle(x, y, 6 if value < 4 else 4, OBS_COLOR, 'white', 1)
    c.circle(cx, cy, 10, 'navy')
    legend(c, 135, 855, [('Measured', OBS_COLOR), ('Unweighted', BASE_COLOR),
                         ('3× weighted', SEL_COLOR), ('Persistence', PERSIST_COLOR)][:3 if horizon is None else 4], 199)
    caption(c, 128, 910, 'Decoder outputs are unclipped; the recorded sensor caps ranges at 4 m.')
    c.panel((996, 261, 1824, 949))
    heading(c, 1029, 287, 'Fresh-set class errors', '57 windows · 20 trajectories · mean absolute error in meters')
    for x, label, color in [(1325, 'Unweighted', BASE_COLOR), (1493, '3× weighted', SEL_COLOR),
                             (1662, 'Persistence', 'amber')]:
        c.text(x, 389, label, 21, color, True, anchor='mt')
    for i, metric in enumerate(CLASSES):
        y = 428 + 85 * i
        c.rect((1028, y, 1789, y + 70), FAINT if i == 1 else 'soft', radius=10)
        c.text(1045, y + 23, metric, 24, 'navy', True)
        for (x, color), model in zip(((1325, BASE_COLOR), (1493, SEL_COLOR), (1662, 'amber')), scores):
            c.text(x, y + 18, f'{model[i]:.3f}' if model is not None else '–', 30, color, True, anchor='mt')
    if horizon is None:
        improvement = 100 * (1 - scores[1][1] / scores[0][1])
        callout = f'{improvement:.0f}% lower obstacle posterior error'
        explanation = 'Aggregate error grew because maximum-range returns dominated the fresh sample.'
    else:
        callout = 'Persistence had the lowest aggregate MAE'
        explanation = 'Both forecasts use the same recorded future action sequence. Persistence copies the current scan. In this suite 91–92% of future rays were at max range.'
    c.text(1029, 711, callout, 27, 'teal', True)
    c.text(1029, 764, explanation, 24, 'ink', max_width=751)
    caption(c, 1029, 910, 'A 1 step   S 5 steps   D 15 steps   W toggle posterior')


def select_trial(index):
    def choose(state):
        state.values['trial_index'] = index
        state.values['trial_restart'] = True
    return choose


def replay_time(state, seconds):
    if state.values.pop('trial_restart', False):
        state.values['trial_offset'] = seconds
    offset = state.values.get('trial_offset', 0)
    if seconds < offset:
        offset = state.values['trial_offset'] = 0
    return seconds - offset


def trace_map(c, rows, current_index):
    x0, y0, x1, y1 = 161, 413, 926, 837
    goal = rows[0]['goal_x_m'], rows[0]['goal_y_m']
    start = rows[0]['x_m'], rows[0]['y_m']
    route = [start, *((r['after_x_m'], r['after_y_m']) for r in rows)]
    lo_x = min(p[0] for p in (*route, (goal[0] - .16, goal[1])))
    hi_x = max(p[0] for p in (*route, (goal[0] + .16, goal[1])))
    lo_y = min(p[1] for p in (*route, (goal[0], goal[1] - .16)))
    hi_y = max(p[1] for p in (*route, (goal[0], goal[1] + .16)))
    scale = min((x1 - x0 - 64) / (hi_x - lo_x), (y1 - y0 - 56) / (hi_y - lo_y))
    center = (hi_x + lo_x) / 2, (hi_y + lo_y) / 2
    grid_bg = '#f4f8fa'
    c.rect((x0, y0, x1, y1), grid_bg, 'rule', width=2, radius=10)
    def project(point):
        return ((x0 + x1) / 2 + (point[0] - center[0]) * scale,
                (y0 + y1) / 2 - (point[1] - center[1]) * scale)
    for m in range(-12, 16):
        gx, gy = project((.25 * m, .25 * m))
        if x0 + 6 <= gx <= x1 - 6:
            c.line((gx, y0 + 6), (gx, y1 - 6), 'rule', 1)
        if y0 + 6 <= gy <= y1 - 6:
            c.line((x0 + 6, gy), (x1 - 6, gy), 'rule', 1)
    points = [project(p) for p in route]
    gx, gy = project(goal)
    c.circle(gx, gy, .16 * scale, '#e7f2ec', 'teal', 3)
    c.circle(gx, gy, 9, 'teal', 'white', 2)
    c.path(points, AIR_BLUE, 6)
    c.path(points[:current_index + 2], 'blue', 7)
    c.circle(*points[0], 8, 'navy', 'white', 2)
    c.circle(*points[-1], 8, 'red', 'white', 2)
    point = points[current_index + 1]
    c.circle(*point, 13, 'blue', 'white', 3)
    length = .25 * scale
    c.line((x0 + 20, y1 - 23), (x0 + 20 + length, y1 - 23), 'ink', 4)
    c.text(x0 + 20, y1 - 53, '0.25 m', 18, 'ink')


def trace_distance(c, rows, index):
    x, y, w, h = 1011, 474, 453, 209
    distance = [row['next_target_distance_m'] for row in rows]
    maximum = math.ceil(max(distance) * 2) / 2
    def project(i, v):
        return x + w * i / (len(rows) - 1), y + h * (1 - v / maximum)
    c.rect((x, y, x + w, y + h), 'soft', 'rule', width=2, radius=8)
    c.path([project(i, .16) for i in (0, len(rows) - 1)], 'teal', 3)
    c.path([project(i, r) for i, r in enumerate(distance)], AIR_BLUE, 4)
    c.path([project(i, r) for i, r in enumerate(distance[:index + 1])], 'blue', 4)
    c.circle(*project(index, distance[index]), 7, 'blue')
    caption(c, x + 10, y + 10, 'Goal error (m) per decision')


@with_evidence
def draw_navigation(c, s, t):
    seed = TRIALS[s.values.get('trial_index', 0)]
    rows = load_trace(seed)
    fresh = read_json(EVIDENCE / 'fresh_metrics.json')
    trial = fresh['selected']['combined']
    local = replay_time(s, t)
    idx = min(int(local * 18), len(rows) - 1)
    record = rows[idx]
    final = rows[-1]
    c.panel((96, 261, 969, 949))
    heading(c, 128, 289, f'Layout {seed} · red waypoint', 'Recorded selected-model trajectory · planar MuJoCo position')
    trace_map(c, rows, idx)
    legend(c, 160, 861, [('Robot / traveled path', 'blue'), ('Waypoint', 'teal'), ('Terminal position', 'red')], 250)
    caption(c, 160, 912, 'A 1302 overshoot   S 1300 timeout   D 1304 short hold')
    c.panel((992, 261, 1824, 949))
    heading(c, 1025, 289, 'Closed-loop replay', 'Recorded policy commands and simulator feedback')
    if seed in (1302, 1300):
        c.gif(DEMONSTRATIONS / f'selected_3x_nominal_{seed}_red.gif', (1018, 388, 1475, 721), local * 1.8)
    else:
        trace_distance(c, rows, idx)
    c.text(1496, 397, final['reason'].upper(), 31, 'red' if final['reason'] == 'collision' else 'amber', True)
    values = (
        (f"{record['step']} / {len(rows)}", 'Decision'),
        (f"{record['next_target_distance_m']:.3f} m", 'Current goal error'),
        (f"{min(r['next_target_distance_m'] for r in rows):.3f} m", 'Minimum goal error'),
        (f"{record['arrival_hold']} / 3", 'Consecutive qualifying stops'),
    )
    for i, (value, label) in enumerate(values):
        y = 449 + i * 70
        c.text(1496, y, value, 25, 'navy', True)
        caption(c, 1496, y + 31, label)
    c.line((1025, 740), (1790, 740), 'rule', 2)
    outcomes = trial['outcomes']
    arrivals = outcomes.get('arrival', 0)
    c.text(1025, 764, f"{arrivals}/{trial['trials']} arrivals  ·  {outcomes['collision']} collisions  ·  {outcomes['timeout']} timeouts",
           29, 'red', True)
    c.text(1025, 820, 'Arrival required ≤0.16 m, measured planar speed <0.07 m/s and commanded forward speed <0.01 m/s for 3 decisions.',
           24, 'ink', max_width=763)
    caption(c, 1025, 908, 'Independent nominal and recovery trials · original success criteria')


SCENES = [
    Scene('q1-sensors', 'What the Go2 observes and commands',
          'A MuJoCo robot approaches a waypoint while avoiding contact with the red and blue station panels.',
          'q1', draw_sensors, controls={
              'a': ('All rays', set_value('sensors', 'all')),
              's': ('Obstacle returns', set_value('sensors', 'hits')),
              'd': ('Action mapping', set_value('sensors', 'action'))}),
    Scene('q1-rssm', 'Learning a compact world model',
          'DreamerV3 combines a deterministic record of the past with a distribution over latent alternatives.',
          'q1', draw_rssm, controls={
              'a': ('Posterior', set_value('rssm', 'posterior')),
              's': ('Prior', set_value('rssm', 'prior')),
              'd': ('KL loss', set_value('rssm', 'kl'))}),
    Scene('q1-symlog', 'Learning across large and small values',
          'Symlog compresses observation targets. A two-hot distribution represents rewards and values.',
          'q1', draw_symlog, controls={
              'a': ('Decrease input', shift_input(-1)),
              's': ('Increase input', shift_input(1)),
              'd': ('Change two-hot example', cycle_twohot)}),
    Scene('q1-imagination', 'Practice inside the latent model',
          'A short rollout trains the policy and critic using predicted rewards and continuation.',
          'q1', draw_imagination, controls={
              'a': ('Policy rollout', set_value('imagination', 'rollout')),
              's': ('Prediction uncertainty', set_value('imagination', 'branches')),
              'd': ('Critic bootstrap', set_value('imagination', 'critic'))}),
    Scene('q1-training', 'Replay, weighting and checkpoint selection',
          'Expert-seeded replay added goal-stop examples. A matched development suite selected the frozen checkpoint.',
          'q1', draw_training),
    Scene('q1-forecast', 'Better obstacle estimates, worse overall forecasts',
          'A recorded LiDAR example and independent class-specific errors tell different parts of the story.',
          'q1', draw_forecast, controls={
              'a': ('1 step', select_forecast(1)), 's': ('5 steps', select_forecast(5)),
              'd': ('15 steps', select_forecast(15)), 'w': ('Posterior / forecast', switch('posterior'))}),
    Scene('q1-navigation', 'Getting close did not produce a safe stop',
          'The frozen policy reached the goal zone in some trials. It never met the sustained stop rule.',
          'q1', draw_navigation, controls={
              'a': ('1302 overshoot', select_trial(0)), 's': ('1300 timeout', select_trial(1)),
              'd': ('1304 short hold', select_trial(2))}),
]
