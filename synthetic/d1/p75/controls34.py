"""Pixel-only local refinement controls for the frozen Pilot 33 fitters.

Within each working family, a shared-PSF run determines N(Y), its number of
all-branch nuisance-refit calls, including initialization and rejected
backtracking trials. Starting independently from the untouched local state,
the refined-local control makes exactly N(Y) all-branch warm calls with the
same LM-step cap, leaving each image's eta free and retaining its own prior.
All three mark branches survive every warm call; near sources are not reseeded.

This matches scheduled warm-refit calls and step caps, not actual LM steps,
linear algebra, initial candidate counts or elapsed time. Angular starts are
caps. A hybrid angular start can test both zero and seeded near candidates.
Shared fitting retains one eta prior per field; local fitting retains sixteen.
The refined-local algorithm is image-only but uses the shared run to obtain
its budget: standalone timing must therefore include that scheduler run.
"""
from pathlib import Path
import hashlib
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'reference33'
if str(REFERENCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE))
import gls33
import hybrid33
import field33

for _module in (gls33, hybrid33, field33):
    if Path(_module.__file__).resolve().parent != REFERENCE:
        raise ImportError('Pilot 34 requires its own immutable reference33 modules')

CHANNELS = ['gaussian_local', 'gaussian_refined', 'gaussian_shared',
            'hybrid_local', 'hybrid_refined', 'hybrid_shared']
FAMILIES = ['gaussian', 'hybrid']
STATUS = ['iteration_limit', 'eta_step_small', 'objective_gain_small',
          'no_decreasing_profile_step', 'invalid_profile_curvature']
SHARED_COLUMNS = ['eta', 'objective', 'refits', 'accepted_steps', 'status_index',
                  'initial_eta', 'initial_objective', 'initial_median_fallback']
BUDGET_COLUMNS = ['shared_refits', 'local_refits', 'branch_refinements_each',
                  'refit_steps_cap', 'scheduled_branch_steps_each',
                  'local_initial_objective', 'local_refined_objective',
                  'local_objective_gain', 'max_branch_score_increase',
                  'local_eta_change_max']
TIMING_SEMANTICS = {
    'array': 'Incremental elapsed seconds in CHANNELS order; each phase runs once.',
    'local': 'Initial local fit only.',
    'refined': 'Extra local warm calls only; excludes initial fit and budget discovery.',
    'shared': 'Shared scheduler/refits only; excludes the initial local fit.',
    'standalone_local': 'seconds[base]',
    'standalone_refined': 'seconds[base]+seconds[base+1]+seconds[base+2]',
    'standalone_shared': 'seconds[base]+seconds[base+2]',
    'all_three_together': 'seconds[base]+seconds[base+1]+seconds[base+2]',
    'limitation': 'Elapsed times are diagnostic under the recorded worker setup, not matched work.'
}
LOCAL_SCORE_ATOL = 2.e-8
LOCAL_SCORE_RTOL = 2.e-10


def _integer(config, key, lower):
    value = config[key]
    if isinstance(value, (bool, np.bool_)) or int(value) != value or int(value) < lower:
        raise ValueError(f'{key} must be an integer >= {lower}')
    return int(value)


def validate_config(config):
    """Validate matched caps without reading truth or any simulation metadata."""
    for key in ['gaussian_starts', 'hybrid_starts', 'shared_backtracks']:
        _integer(config, key, 1)
    for key in ['gaussian_steps', 'hybrid_steps', 'shared_refit_steps', 'shared_outer', 'nmax']:
        _integer(config, key, 0)
    if config['gaussian_starts'] != config['hybrid_starts']:
        raise ValueError('The initial angular-start caps must match across families')
    if config['gaussian_steps'] != config['hybrid_steps']:
        raise ValueError('The initial LM-step caps must match across families')
    if config['nmax'] > hybrid33.MAX_NEIGHBORS:
        raise ValueError('Near-source cap exceeds the native parameterization')
    for key in ['radius', 'shared_max_eta_step', 'shared_eta_tolerance']:
        if not np.isfinite(config[key]) or float(config[key]) <= 0:
            raise ValueError(f'{key} must be finite and positive')
    return config


def _images(images):
    y = np.ascontiguousarray(images, dtype=np.float64)
    if y.size != 16 * 169 or not np.isfinite(y).all():
        raise ValueError('A finite field of sixteen 13x13 images is required')
    return y.reshape(16, 169)


def _array_state_hashes(state):
    return {key: hashlib.sha256(value.tobytes()).hexdigest()
            for key, value in state.items() if isinstance(value, np.ndarray)}


def _check_result(result):
    out, pars, state = result
    if out.shape != (16, 6) or pars.shape != (16, 32) or state['scores'].shape != (16, 3):
        raise ValueError('Unexpected native result shape')
    if not all(np.isfinite(v).all() for v in (out, pars, state['scores'], state['parameters'])):
        raise FloatingPointError('Nonfinite native output; no image is discarded')
    branches = np.argmin(state['scores'], axis=1)
    if not np.array_equal(out[:, 1], branches):
        raise AssertionError('Winner does not match the retained all-branch scores')
    selected = state['scores'][np.arange(16), branches]
    if not np.allclose(out[:, 3], selected, rtol=0., atol=1.e-10):
        raise AssertionError('Returned selected score differs from its branch state')


def warm_models(config, w=.5, E=1024):
    """Prepare matrices before a Linux fork; no image results are cached."""
    validate_config(config)
    gls33.model(w, E)
    hybrid33.model(w, E, radius=config['radius'])


def fit_family(images, config, family, w=.5, E=1024, return_states=False):
    """Return all three procedures for one family from exactly the same pixels.

    Returns (raw[16,3,6], parameters[16,3,32], shared[8], budget[10],
    incremental_seconds[3], details). Channel order is local, refined, shared.
    details carries all local objective checkpoints and the shared trace.
    Optional states are for audits and are never needed by the predictor.
    """
    validate_config(config)
    if family not in FAMILIES:
        raise ValueError('Unknown working family')
    if not np.isfinite([w, E]).all() or w <= 0 or E <= 0:
        raise ValueError('Finite positive acquisition settings are required')
    y = _images(images)
    module = gls33 if family == 'gaussian' else hybrid33
    kwargs = dict(w=w, E=E, starts=int(config[family + '_starts']),
                  steps=int(config[family + '_steps']))
    if family == 'hybrid':
        kwargs.update(radius=float(config['radius']), nmax=int(config['nmax']))
    begun = time.perf_counter()
    local = module.fit(y, **kwargs, return_state=True)
    initial_seconds = time.perf_counter() - begun
    _check_result(local)
    state_hashes = _array_state_hashes(local[2])
    initial_out = local[0].copy()
    initial_pars = local[1].copy()

    begun = time.perf_counter()
    common = field33.fit_shared(y, w, E, family=family,
        radius=float(config['radius']), nmax=int(config['nmax']),
        starts=int(config[family + '_starts']), local_steps=int(config[family + '_steps']),
        refit_steps=int(config['shared_refit_steps']), max_outer=int(config['shared_outer']),
        max_backtrack=int(config['shared_backtracks']),
        max_eta_step=float(config['shared_max_eta_step']),
        eta_tolerance=float(config['shared_eta_tolerance']),
        local_result=local, return_state=True)
    shared_seconds = time.perf_counter() - begun
    _check_result((common[0], common[1], common[3]))
    diagnostic = common[2]
    n_refits = int(diagnostic['refits'])
    if n_refits != diagnostic['refits'] or not 1 <= n_refits <= 1 + config['shared_outer'] * config['shared_backtracks']:
        raise AssertionError('Shared refit count is outside its declared schedule')

    # These states are not seeded with the fitted common eta. All branches
    # begin at the initial local solution, with their own original eta.
    refined = local
    trace = [dict(call=0, objective=float(local[0][:, 3].sum()),
                  max_branch_score_increase=0., eta_std=float(np.std(local[0][:, 5])))]
    kwargs['steps'] = int(config['shared_refit_steps'])
    begun = time.perf_counter()
    largest_increase = -np.inf
    for call in range(1, n_refits + 1):
        previous_scores = refined[2]['scores'].copy()
        candidate = module.fit(y, **kwargs, state=refined[2], fixed_eta=None, return_state=True)
        _check_result(candidate)
        changes = candidate[2]['scores'] - previous_scores
        max_increase = float(np.max(changes))
        largest_increase = max(largest_increase, max_increase)
        tolerance = LOCAL_SCORE_ATOL + LOCAL_SCORE_RTOL * np.abs(previous_scores)
        if np.any(changes > tolerance):
            raise AssertionError('Local warm refinement increased a complete branch score')
        refined = candidate
        trace.append(dict(call=call, objective=float(refined[0][:, 3].sum()),
                          max_branch_score_increase=max_increase,
                          eta_std=float(np.std(refined[0][:, 5]))))
    refinement_seconds = time.perf_counter() - begun
    if _array_state_hashes(local[2]) != state_hashes:
        raise AssertionError('The initial all-branch state was mutated')
    if not np.array_equal(initial_out, local[0]) or not np.array_equal(initial_pars, local[1]):
        raise AssertionError('The initial selected result was mutated')

    initial_objective = trace[0]['objective']
    refined_objective = trace[-1]['objective']
    shared = np.array([diagnostic['eta'], diagnostic['objective'], n_refits,
        diagnostic['accepted_steps'], STATUS.index(diagnostic['status']),
        diagnostic['initial_eta'], diagnostic['initial_objective'],
        int(diagnostic['trace'][0]['fallback_median'])], dtype=float)
    budget = np.array([n_refits, len(trace) - 1, 48 * n_refits,
        config['shared_refit_steps'], 48 * n_refits * config['shared_refit_steps'],
        initial_objective, refined_objective, initial_objective - refined_objective,
        largest_increase, float(np.max(np.abs(refined[0][:, 5] - local[0][:, 5])))], dtype=float)
    seconds = np.array([initial_seconds, refinement_seconds, shared_seconds])
    details = dict(family=family, shared=diagnostic, local_refinement_trace=trace,
        image_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        initial_state_unchanged=True, initial_state_array_sha256=state_hashes,
        local_score_tolerance=dict(atol=LOCAL_SCORE_ATOL, rtol=LOCAL_SCORE_RTOL),
        standalone_seconds=dict(local=initial_seconds, shared=initial_seconds + shared_seconds,
            refined=initial_seconds + shared_seconds + refinement_seconds))
    if return_states:
        details['states'] = dict(local=local[2], refined=refined[2], shared=common[3])
    raw = np.stack([local[0], refined[0], common[0]], axis=1)
    parameters = np.stack([local[1], refined[1], common[1]], axis=1)
    return raw, parameters, shared, budget, seconds, details


def predict_all(images, config, w=.5, E=1024, return_states=False):
    """Six predeclared image-only procedures; no per-image method selection."""
    y = _images(images)
    results = [fit_family(y, config, family, w, E, return_states) for family in FAMILIES]
    return (np.concatenate([v[0] for v in results], axis=1),
            np.concatenate([v[1] for v in results], axis=1),
            np.stack([v[2] for v in results]), np.stack([v[3] for v in results]),
            np.concatenate([v[4] for v in results]), [v[5] for v in results])
