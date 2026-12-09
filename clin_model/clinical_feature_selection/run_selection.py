"""Reproduce the locked clinical feature selection analysis from its source workbook."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys

# A single BLAS thread keeps these small fits fast and numerically reproducible.
for setting in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[setting] = '1'

import numpy as np
from openpyxl import load_workbook


SOURCE_HASH = 'c59fa79328d68fd29bd019243cd219ac16cac80bafafb57cd569ca3a71a45eab'
FEATURE_SPEC = Path(__file__).with_name('feature_spec.json')
SPEC_HASH = '19d582c5fa821fc009fdae133217737c99e2923d91a4ce079862972346f76f50'
EXPECTED_COHORTS = {'训练集': 420, '内部验证集': 129, '外部验证集': 100}
FIXED = {'pT': 1, 'pN': 0, 'pAJCC': 1, 'Treatment': 0}
MARKERS = {'Perineural invasion': 'PNI', 'Intravascular cancer thrombus': 'LVI'}
SEED = 20261102
GAMMAS = (0.0001, 0.001, 0.01, 0.1)
LAMBDAS = np.logspace(-1, -5, 90)
NONZERO = 1e-7
KKT_TOL = 1e-9


def load_features():
    features = json.loads(FEATURE_SPEC.read_text(encoding='utf-8'))
    normalized = json.dumps(features, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    if hashlib.sha256(normalized).hexdigest() != SPEC_HASH:
        raise ValueError('The locked feature specification has changed.')
    names = [f['variable'] for f in features]
    if len(names) != 33 or len(set(names)) != 33 or set(names) & {'ID', 'model_group', 'Recurrence'}:
        raise ValueError('Expected 33 unique predictors and no identifier, cohort or outcome fields.')
    if {f['variable']: f['reference'] for f in features if f['fixed']} != FIXED:
        raise ValueError('The prespecified factors or their reference categories have changed.')
    return features


def numeric(value, column):
    if value is None or (isinstance(value, str) and not value.strip()):
        return np.nan
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid numeric value in {column}.') from exc
    if not np.isfinite(value):
        raise ValueError(f'Nonfinite numeric value in {column}.')
    return value


def load_training(workbook_path, features):
    source = workbook_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise ValueError('Input does not match the locked source workbook (SHA-256 mismatch).')
    workbook = load_workbook(BytesIO(source), read_only=True, data_only=True)
    train, outcome = [], []
    counts = dict.fromkeys(EXPECTED_COHORTS, 0)
    seen = set()
    try:
        records = workbook['总表'].iter_rows(min_row=2, values_only=True)
        headers = [str(value).strip() for value in next(records)]
        names = [f['variable'] for f in features]
        columns = {}
        for name in ['ID', 'model_group', 'Recurrence', *names]:
            if headers.count(name) != 1:
                raise ValueError(f'Expected exactly one {name} column.')
            columns[name] = headers.index(name)
        for row in records:
            patient = row[columns['ID']]
            if patient is None:
                continue
            if patient in seen:
                raise ValueError('A patient identifier is duplicated in the cohort workbook.')
            seen.add(patient)
            cohort = row[columns['model_group']]
            if cohort not in counts:
                raise ValueError('An unrecognized cohort label was encountered.')
            counts[cohort] += 1
            if cohort != '训练集':
                continue  # No validation predictors or outcomes are used by this analysis.
            event = numeric(row[columns['Recurrence']], 'Recurrence')
            if event not in (0, 1):
                raise ValueError('The training outcome must be coded 0 or 1.')
            values = [numeric(row[columns[name]], name) for name in names]
            for j, name in enumerate(names):
                value = values[j]
                if name in MARKERS and not np.isnan(value) and value not in (0, 1):
                    if not 0 < value < 1:
                        raise ValueError(f'Unexpected nonbinary marker code in {name}.')
                    # Restore the previously filled marker fraction to missing.
                    values[j] = np.nan
            train.append(values)
            outcome.append(event)
    finally:
        workbook.close()
    if counts != EXPECTED_COHORTS or len(seen) != 649 or len(outcome) != 420 or sum(outcome) != 154:
        raise ValueError('Cohort sizes or the training event count do not match the locked study.')
    return np.asarray(train), np.asarray(outcome)


def stratified_folds(y):
    rng = np.random.default_rng(SEED)
    assignment = np.full(len(y), -1, dtype=int)
    for value, order in ((1, (0, 1, 2, 3, 4)), (0, (4, 0, 1, 2, 3))):
        indices = np.flatnonzero(y == value)
        rng.shuffle(indices)
        for fold, part in zip(order, np.array_split(indices, 5), strict=True):
            assignment[part] = fold
    if np.any(assignment < 0) or np.bincount(assignment).tolist() != [84] * 5:
        raise ValueError('Unexpected cross-validation fold sizes.')
    if np.bincount(assignment, weights=y).tolist() != [31, 31, 31, 31, 30]:
        raise ValueError('Unexpected cross-validation event counts.')
    return assignment


def design(fit, holdout, features):
    fit_columns, holdout_columns, terms = [], [], []
    unseen = {}
    for j, factor in enumerate(features):
        name = factor['variable']
        a, b = fit[:, j].copy(), holdout[:, j].copy()
        observed = a[~np.isnan(a)]
        if not len(observed):
            raise ValueError(f'{name} has no observed value in a fitting fold.')
        categorical = factor['kind'] == 'categorical'
        if categorical or name in MARKERS:
            levels, counts = np.unique(observed, return_counts=True)
            fill = levels[counts == counts.max()].min()
        else:
            fill = np.median(observed)
        a[np.isnan(a)] = fill
        b[np.isnan(b)] = fill
        if categorical:
            levels = np.unique(a)
            novel = int((~np.isin(b, levels)).sum())
            if novel:
                unseen[name] = novel
            for level in levels:
                if level != factor['reference']:
                    fit_columns.append((a == level).astype(float))
                    holdout_columns.append((b == level).astype(float))
                    terms.append((name, float(level), factor['reference'], factor['fixed']))
        else:
            fit_columns.append(a)
            holdout_columns.append(b)
            terms.append((name, None, None, factor['fixed']))
    fit_matrix, holdout_matrix = np.column_stack(fit_columns), np.column_stack(holdout_columns)
    center = fit_matrix.mean(axis=0)
    scale = np.sqrt(((fit_matrix - center) ** 2).mean(axis=0))  # Population SD, ddof=0.
    scale[scale < 1e-14] = 1.0
    z = np.column_stack((np.ones(len(fit)), (fit_matrix - center) / scale))
    v = np.column_stack((np.ones(len(holdout)), (holdout_matrix - center) / scale))
    ridge = np.r_[False, [t[3] for t in terms]]
    return z, v, ridge, terms, center, scale, unseen


def nll(eta, y):
    return float(np.mean(np.logaddexp(0, eta) - y * eta))


def smooth_gradient(z, y, b, ridge, gamma):
    eta = z @ b
    p = np.exp(-np.logaddexp(0, -eta))
    gradient = z.T @ (p - y) / len(y)
    gradient[ridge] += gamma * b[ridge]
    return gradient


def residual(gradient, b, lasso, lam):
    active = lasso & (np.abs(b) > 1e-10)
    inactive = lasso & ~active
    r = np.abs(gradient)
    r[active] = np.abs(gradient[active] + lam * np.sign(b[active]))
    r[inactive] = np.maximum(np.abs(gradient[inactive]) - lam, 0)
    return float(r.max())


def fit_path(z, y, ridge, gamma):
    # Intercept is excluded from both penalty masks.
    lasso = ~ridge
    lasso[0] = False
    lipschitz = float(np.linalg.eigvalsh(z.T @ z / (4 * len(y)))[-1]) + gamma
    b = np.zeros(z.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    for lam in LAMBDAS:
        accelerated = b.copy()
        momentum = 1.0
        for iteration in range(1, 50001):
            proposal = accelerated - smooth_gradient(z, y, accelerated, ridge, gamma) / lipschitz
            values = proposal[lasso]
            proposal[lasso] = np.sign(values) * np.maximum(np.abs(values) - lam / lipschitz, 0)
            next_momentum = (1 + np.sqrt(1 + 4 * momentum * momentum)) / 2
            next_step = proposal + (momentum - 1) / next_momentum * (proposal - b)
            if np.dot(accelerated - proposal, proposal - b) > 0:
                next_momentum = 1.0
                next_step = proposal.copy()
            b, accelerated, momentum = proposal, next_step, next_momentum
            if iteration % 25 == 0:
                kkt = residual(smooth_gradient(z, y, b, ridge, gamma), b, lasso, lam)
                if kkt < KKT_TOL:
                    break
        else:
            raise RuntimeError(f'Optimization did not converge: gamma={gamma}, lambda={lam}, KKT={kkt}.')
        yield b, kkt


def select(x, y, features):
    folds = stratified_folds(y)
    losses = np.full((5, len(GAMMAS), len(LAMBDAS)), np.nan)
    paths, fold_terms, fold_audit = [], [], []
    max_kkt = 0.0
    for fold in range(5):
        h = folds == fold
        z, v, ridge, terms, _, _, unseen = design(x[~h], x[h], features)
        coefficients_by_gamma = []
        for gi, gamma in enumerate(GAMMAS):
            coefficients = []
            for li, (b, kkt) in enumerate(fit_path(z, y[~h], ridge, gamma)):
                losses[fold, gi, li] = 2 * nll(v @ b, y[h])
                coefficients.append(b)
                max_kkt = max(max_kkt, kkt)
            coefficients_by_gamma.append(coefficients)
        paths.append(np.asarray(coefficients_by_gamma))
        fold_terms.append(terms)
        fold_audit.append({'fold': fold + 1, 'n_held_out': int(h.sum()), 'events_held_out': int(y[h].sum()),
                           'design_columns': len(terms), 'held_out_unseen_category_counts': unseen})
        print(f'Completed fold {fold + 1}/5', flush=True)
    if not np.isfinite(losses).all():
        raise RuntimeError('Every parameter pair must have a finite loss for each of the five folds.')
    average = losses.mean(axis=0)
    se = losses.std(axis=0, ddof=1) / np.sqrt(5)
    gi, li = (int(i) for i in np.unravel_index(np.argmin(average), average.shape))
    gamma, lam = GAMMAS[gi], float(LAMBDAS[li])

    z, _, ridge, terms, center, scale, _ = design(x, x[:0], features)
    # Same objective and warm-start path as the locked analysis. No extra selection rule.
    b, final_kkt = list(fit_path(z, y, ridge, gamma))[li]
    active = {term[0] for term, beta in zip(terms, b[1:], strict=True) if abs(beta) > NONZERO}
    selected = [f['variable'] for f in features if not f['fixed'] and f['variable'] in active]
    ranking = np.sort(average, axis=None)
    cv_rows = [(g, float(l), *losses[:, i, j], average[i, j], se[i, j], (i, j) == (gi, li))
               for i, g in enumerate(GAMMAS) for j, l in enumerate(LAMBDAS)]
    factors = []
    for f in features:
        name = f['variable']
        count = sum(any(term[0] == name and abs(beta) > NONZERO
                        for term, beta in zip(t, p[gi, li, 1:], strict=True))
                    for t, p in zip(fold_terms, paths, strict=True))
        factors.append((name, MARKERS.get(name, name), 'L2' if f['fixed'] else 'L1',
                        f['fixed'] or name in active, count))
    summary = {'training_n': len(y), 'training_events': int(y.sum()), 'seed': SEED,
               'parameters_evaluated': int(average.size), 'cv_fits': int(losses.size),
               'gamma': gamma, 'lambda': lam, 'mean_held_out_binomial_deviance': float(average[gi, li]),
               'fold_deviance_standard_error': float(se[gi, li]), 'runner_up_difference': float(ranking[1] - ranking[0]),
               'gamma_at_grid_upper_bound': gi == len(GAMMAS) - 1, 'max_cv_kkt_residual': max_kkt,
               'final_kkt_residual': final_kkt, 'selected_additional_factors': [MARKERS.get(n, n) for n in selected],
               'selected_additional_variable_names': selected, 'fold_audit': fold_audit,
               'source_workbook_sha256': SOURCE_HASH, 'feature_spec_sha256': SPEC_HASH,
               'python_version': sys.version.split()[0], 'numpy_version': np.__version__}
    coef_rows = [('Intercept', '', '', 'none', b[0], b[0] - b[1:] @ (center / scale))]
    coef_rows.extend((name, level, ref, 'L2' if fixed else 'L1', beta, beta / sd)
                     for (name, level, ref, fixed), beta, sd in zip(terms, b[1:], scale, strict=True))
    return summary, cv_rows, coef_rows, factors


def write_csv(path, columns, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Authorized copy of the locked study workbook')
    parser.add_argument('--output', required=True, type=Path, help='New folder for aggregate output files')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must name a new folder.')
    features = load_features()
    x, y = load_training(args.input, features)
    summary, cv_rows, coefs, factors = select(x, y, features)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output/'cv_grid.csv', ('gamma', 'lambda', 'fold1_deviance', 'fold2_deviance', 'fold3_deviance',
              'fold4_deviance', 'fold5_deviance', 'mean_deviance', 'se', 'selected'), cv_rows)
    write_csv(args.output/'coefficients.csv', ('predictor', 'level', 'reference', 'penalty',
              'coefficient_standardized', 'coefficient_original'), coefs)
    write_csv(args.output/'factors.csv', ('predictor', 'label', 'penalty', 'selected', 'nonzero_cv_fit_count'), factors)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Selected gamma={summary["gamma"]}, lambda={summary["lambda"]}; '
          f'additional predictors: {", ".join(summary["selected_additional_factors"])}')


if __name__ == '__main__':
    main()
