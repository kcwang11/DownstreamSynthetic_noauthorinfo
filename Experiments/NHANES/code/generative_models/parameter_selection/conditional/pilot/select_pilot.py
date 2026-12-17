"""Compare checkpoint, variance and marginal covariate choices on the two NHANES pilot replications."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from run import component

    component("pilot")
    raise SystemExit

import csv
import json
import shutil
import zipfile

import joblib
import numpy as np
import torch
from generative_models.final_run.conditional.conditional import (
    Diffusion,
    betas,
    fit_diffusion,
    fit_means,
)
from regressions.final_run.baseline.baseline import coefficient, oof_means
from run import (
    LOCAL_DATA,
    SPLITS,
    VERIFY,
    archived,
    case_key,
    logs,
    ncseed,
    read,
    run_gpu,
    seed,
    write,
)
from run import settings as config_for

WORK = logs("pilot")
DATA = LOCAL_DATA
CHOICES = WORK / "development_choices"
REFERENCE = WORK / "diagnostic_design"
RESIDUALS = WORK / "residuals"
BALANCE = WORK / "balance"
MARGINAL = BALANCE / "Z500"
OUTCOMES = {1: "hdl", 2: "sbp"}
PILOT = [(g, n, r) for g in (1, 2) for n in (500, 2000, 8000) for r in (0, 1)]
UPDATES = [500, 1000, 1500, 2000, 4000]
PROFILES = {"half_primary_radius": 0.5, "primary": 1.0, "double_primary_radius": 2.0}


def zkey(n, r):
    return f"d1_n{n}_r{r}"


def gpu(stage, *args):
    run_gpu("pilot", stage, *args)


def worker(stage, *args):
    initialize()
    if stage == "marginal":
        marginal_fit(*args)
    elif stage == "responses":
        fit_candidates(tuple(args))
    elif stage == "compare-z":
        zfit(*args)
    elif stage == "compare-responses":
        responses(tuple(args))
    else:
        raise ValueError(stage)


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pilot_seed(*parts):
    return int(np.random.SeedSequence([2026112209, *parts]).generate_state(1)[0] % (2**31 - 1))


def legal_z(z, groups):
    if z.ndim != 2 or z.shape[1] != 18 or not np.isfinite(z).all():
        raise ValueError("Expected finite18-column NHANES Z.")
    if not np.all((z[:, :4] >= 0) & (z[:, :4] <= 1)):
        raise ValueError("Numeric Z outside public scaled range.")
    for group in groups:
        a = z[:, group]
        if not np.all((a == 0) | (a == 1)) or not np.all(a.sum(1) <= 1):
            raise ValueError("Illegal categorical contrast vertex.")


def initialize():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()


def save_loss(path, model, train, test, ztrain, ztest, base_seed, deploy=None):
    train_loss = model.losses(train, ztrain, seed(base_seed, 0), draws=2)
    test_loss = model.losses(test, ztest, seed(base_seed, 1), draws=2)
    output = dict(
        train_per_record=train_loss.mean((0, 1)),
        test_per_record=test_loss.mean((0, 1)),
        train_per_timestep=train_loss.mean((0, 2)),
        test_per_timestep=test_loss.mean((0, 2)),
    )
    result = dict(
        train_mse=float(train_loss.astype(float).mean()),
        test_mse=float(test_loss.astype(float).mean()),
        train_seed=seed(base_seed, 0),
        test_seed=seed(base_seed, 1),
        draws=2,
        timesteps=200,
    )
    for name, a, b in [("early", 0, 20), ("middle", 20, 100), ("late", 100, 200)]:
        result[name + "_train_mse"] = float(train_loss[:, a:b].astype(float).mean())
        result[name + "_test_mse"] = float(test_loss[:, a:b].astype(float).mean())
    if deploy is not None:
        deployed = model.losses(deploy, ztrain, seed(base_seed, 2), draws=2)
        output["deployed_train_per_record"] = deployed.mean((0, 1))
        result["deployed_train_mse"] = float(deployed.astype(float).mean())
        result["deployed_train_seed"] = seed(base_seed, 2)
    np.savez_compressed(path, **output)
    return result


def conditional_energy(generated, truth, scale):
    blocks = generated.reshape(4, len(truth), -1)
    distance = np.linalg.norm((blocks - truth[None, :, :]) / scale, axis=2).mean(0)
    distance -= 0.25 * (
        np.linalg.norm((blocks[0] - blocks[1]) / scale, axis=1)
        + np.linalg.norm((blocks[2] - blocks[3]) / scale, axis=1)
    )
    return float(distance.mean()), distance


def arrays(g, n, r):
    with np.load(DATA / f"final_g{g}_n{n}_r{r}.npz") as sample:
        return sample["train"], sample["test"], sample["other"]


def prepare():
    choices = config_for("fit_settings")["groups"]
    seeds = config_for("fit_seeds")
    manifest = {}
    selections = config_for("nhanes_pilot_settings")
    write(CHOICES / "selections_frozen.json", selections)
    groups = read(DATA / "cohort_manifest.json")["categorical_z_groups"]
    write(CHOICES / "protocol.json", dict(categorical_z_groups=groups))
    with zipfile.ZipFile(SPLITS / "nhanes_pilot_indices.zip") as z:
        for g, n, r in PILOT:
            key = case_key(g, n, r)
            train, _, _ = arrays(g, n, r)
            params = choices[f"g{g}_n{n}"]["nuisance"]
            target = coefficient(train, params, ncseed(300, r, n))[0]
            spec = seeds[key]
            diagnostic_seed = pilot_seed(g, n, r, 0)
            manifest[key] = dict(
                target_beta=target.tolist(),
                analysis_seed=spec["analysis_seed"],
                release_z_seed=spec["release_z_seed"],
                release_xy_seed=spec["release_xy_seed"],
                diagnostic_z_seed=seed(23, diagnostic_seed),
                diagnostic_xy_seed=seed(24, diagnostic_seed),
            )
            write(
                REFERENCE / "diagnostics/joint_ddpm" / (key + ".json"),
                json.loads(z.read(key + ".json")),
            )

    write(CHOICES / "analysis_manifest.json", manifest)


def marginal_fit(n, r):
    initialize()
    train, _, _ = arrays(1, n, r)
    folder = CHOICES / "Z" / zkey(n, r)
    folder.mkdir(exist_ok=True, parents=True)
    cfg = read(CHOICES / "selections_frozen.json")["z"]["choices"][f"d1_n{n}"]
    groups = read(CHOICES / "protocol.json")["categorical_z_groups"]
    fit_diffusion(
        train[:, 3:],
        None,
        cfg["config"],
        seed(12, 1, n, r),
        [cfg["updates"]],
        lambda u, model: model.save(folder / "model.npz"),
        groups,
    )
    model = Diffusion.load(folder / "model.npz", "cuda")
    for g in (1, 2):
        spec = read(CHOICES / "analysis_manifest.json")[case_key(g, n, r)]
        np.save(
            folder / f"g{g}_diagnostic.npy",
            model.generate(None, spec["diagnostic_z_seed"], size=20000),
        )


def response_inputs(g, n, r):
    import joblib

    train, test, other = arrays(g, n, r)
    held = np.vstack((test, other))
    cfg = config_for("fit_settings")["groups"][f"g{g}_n{n}"]
    models, residual = fit_means(
        train, [dict(family="legacy", **p) for p in cfg["means"]], seed(25, g, n, r)
    )
    key = case_key(g, n, r)
    folder = CHOICES / "means" / key
    folder.mkdir(exist_ok=True, parents=True)
    joblib.dump(models, folder / "means.joblib")
    loc = residual.mean(0)
    center = residual - loc
    factor = np.linalg.cholesky(center.T @ center / n)
    z = np.load(CHOICES / "Z" / zkey(n, r) / f"g{g}_diagnostic.npy")
    predict = lambda x: np.column_stack([model.predict(x) for model in models])
    held_means = predict(held[:, 3:])
    inputs = RESIDUALS / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    np.savez(
        inputs / (key + ".npz"),
        train=train,
        held=held,
        train_target=residual,
        mean_held=held_means,
        held_target=held[:, :3] - held_means,
        residual_location=loc,
        residual_factor=factor,
        whitened_target=np.linalg.solve(factor, center.T).T,
        diagnostic_z=z,
        diagnostic_mean=predict(z),
        response_scale=train[:, :3].std(0),
    )


def checkpoints(n):
    return [0, 100, 250, 500, 750, 1000, 1500, 2000] if n == 500 else [1000, 2000, 3000, 4000]


def families(n):
    return ["white"] if n == 500 else ["standard", "white"]


def modes(n):
    return ["small", "large"] if n == 500 else ["small"]


def candidate_folder(case, family, u, mode):
    return BALANCE / "candidates" / case_key(*case) / f"{family}_u{u}_{mode}"


@torch.no_grad()
def generate(model, condition, seed, mode):
    if mode == "small":
        return model.generate(condition, seed)
    device = model.device
    rng = torch.Generator(device=device).manual_seed(int(seed))
    model.net.eval()
    beta = torch.tensor(betas(model.config["steps"]), dtype=torch.float32, device=device)
    alpha = 1 - beta
    bars = torch.cumprod(alpha, 0)
    loc = torch.tensor(model.location, dtype=torch.float32, device=device)
    sd = torch.tensor(model.scale, dtype=torch.float32, device=device)
    out = []
    for start in range(0, len(condition), 8192):
        z = torch.tensor(
            (condition[start : start + 8192] - model.condition_location)
            / model.condition_scale,
            dtype=torch.float32,
            device=device,
        )
        x = torch.randn((len(z), len(loc)), generator=rng, device=device)
        for j in range(len(beta) - 1, -1, -1):
            t = torch.full((len(x),), j, dtype=torch.long, device=device)
            eps = model.net(x, t, z)
            x0 = (x - torch.sqrt(1 - bars[j]) * eps) / torch.sqrt(bars[j])
            prev = bars[j - 1] if j else torch.ones((), device=device)
            x = (
                torch.sqrt(prev) * beta[j] / (1 - bars[j]) * x0
                + torch.sqrt(alpha[j]) * (1 - prev) / (1 - bars[j]) * x
            )
            if j:
                x += torch.sqrt(beta[j]) * torch.randn(x.shape, generator=rng, device=device)
        out.append((x * sd + loc).double().cpu().numpy())
    return np.vstack(out)


def fit_candidates(case):
    k = case_key(*case)
    done = BALANCE / "gpu" / f"{k}.json"
    if done.exists():
        return
    with np.load(RESIDUALS / "inputs" / f"{k}.npz") as data:
        a = {name: data[name] for name in data.files}
    config = read(CHOICES / "selections_frozen.json")["conditional"][
        f"g{case[0]}_n{case[1]}_boosted_residual"
    ]["config"]
    spec = read(CHOICES / "analysis_manifest.json")[k]
    ids = np.random.default_rng(seed(2026112498, *case)).choice(
        len(a["held"]), 512, replace=False
    )
    ez = np.tile(a["held"][ids, 3:], (4, 1))
    offset = np.tile(a["mean_held"][ids], (4, 1))
    ref = a["train_target"]
    refcov = np.cov(ref, rowvar=False, bias=True)
    refscale = np.sqrt(np.diag(refcov))
    target = np.array(spec["target_beta"])
    for family in families(case[1]):
        white = family == "white"
        loc = a["residual_location"] if white else np.zeros(3)
        factor = a["residual_factor"] if white else np.eye(3)
        train = a["whitened_target"] if white else a["train_target"]
        held = np.linalg.solve(factor, (a["held_target"] - loc).T).T

        def callback(u, model):
            base = candidate_folder(case, family, u, "small")
            base.mkdir(parents=True, exist_ok=True)
            model.save(base / "model.npz")
            native = save_loss(
                base / "native_losses.npz",
                model,
                train,
                held,
                a["train"][:, 3:],
                a["held"][:, 3:],
                seed(15, *case),
            )
            for mode in modes(case[1]):
                folder = candidate_folder(case, family, u, mode)
                folder.mkdir(parents=True, exist_ok=True)
                r = (
                    generate(model, a["diagnostic_z"], spec["diagnostic_xy_seed"], mode)
                    @ factor.T
                    + loc
                )
                q = np.column_stack((r + a["diagnostic_mean"], a["diagnostic_z"]))
                cov = np.cov(r, rowvar=False, bias=True)
                error = float(np.linalg.norm((cov - refcov) / np.outer(refscale, refscale)))
                beta = np.linalg.lstsq(r[:, :2], r[:, 2], rcond=None)[0]
                er = (
                    generate(model, ez, seed(2026112499, *case), mode) @ factor.T + loc + offset
                )
                energy, _ = conditional_energy(er, a["held"][ids, :3], a["response_scale"])
                np.savez_compressed(folder / "screening.npz", matrix=q)
                write(
                    folder / "fit.json",
                    dict(
                        case=case,
                        family=family,
                        updates=u,
                        variance=mode,
                        config=config,
                        native=native,
                        energy=energy,
                        covariance_error=error,
                        raw_coefficient_MSE=float(np.mean((beta - target) ** 2)),
                        raw_beta=beta.tolist(),
                        model_path=str(base / "model.npz"),
                    ),
                )

        cp = checkpoints(case[1])
        if 0 in cp:
            callback(
                0,
                fit_diffusion(
                    train, a["train"][:, 3:], config, seed(14, *case), [0], lambda u, m: None
                ),
            )
        fit_diffusion(
            train,
            a["train"][:, 3:],
            config,
            seed(14, *case),
            [x for x in cp if x > 0],
            callback,
        )
    write(done, dict(complete=True, case=case))


def physical_values(values, outcome, z_only=False):
    from generative_models.final_run.diagnostics.diagnostics import physical

    if z_only:
        values = np.column_stack((np.zeros((len(values), 3)), values))
    return physical(values, "nhanes", outcome)


def diagnostics(case, train, test, other, q, release, anchor, z_only=False):
    import ot
    from generative_models.final_run.diagnostics.diagnostics import (
        cost_matrix,
        exact_w1,
        interval_mask,
        partition,
        reference_score,
    )
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    g, n, r = case
    outcome = OUTCOMES[g]
    w = []
    for sampling in anchor["w1_sampling"]:
        a, b, z = [x[ix] for x, ix in zip([train, test, q], sampling["indices"])]
        if z_only:
            mass = np.full(500, 1 / 500)
            w.append(
                [
                    float(ot.emd2(mass, mass, cdist(a, z), numThreads=1)),
                    float(ot.emd2(mass, mass, cdist(b, z), numThreads=1)),
                ]
            )
        else:
            w.append([exact_w1(a, z, "nhanes"), exact_w1(b, z, "nhanes")])
    location = train.mean(0)
    scale = np.maximum(train.std(0), 1e-8)
    a, b, z, control = [(x - location) / scale for x in [train, test, q, other]]
    km, tl, pl, _ = partition(a, b, anchor["partition_seed"])
    ct = [
        reference_score(a, b, block, tl, pl, km.predict(block))["ct"]
        for block in np.split(z, 10)
    ]
    rng = np.random.default_rng(seed(2026112391, g, n, r, int(z_only)))
    null = []
    for _ in range(20):
        block = control[rng.integers(len(control), size=2000)]
        null.append(reference_score(a, b, block, tl, pl, km.predict(block))["ct"])
    tp, qp, hp, rp = [
        physical_values(x, outcome, z_only)
        for x in [train, q, np.vstack((test, other)), release]
    ]
    counts = {
        name: dict(
            generated=int(interval_mask(tp, qp, "nhanes", outcome, factor).sum()),
            heldout=int(interval_mask(tp, hp, "nhanes", outcome, factor).sum()),
        )
        for name, factor in PROFILES.items()
    }
    tw, vw = np.mean(w, 0)
    result = dict(
        train_w1=float(tw),
        test_w1=float(vw),
        w1_gap_percent=float(100 * (vw / tw - 1)),
        ct=float(np.mean(ct)),
        ct_draws=ct,
        real_control_ct_draws=null,
        ct_control_lower5=float(np.quantile(null, 0.05)),
        ct_control_upper95=float(np.quantile(null, 0.95)),
        tolerance_matches=counts["primary"]["generated"],
        heldout_matches=counts["primary"]["heldout"],
        generated_records=len(q),
        heldout_records=len(hp),
        tolerance_sensitivity=counts,
        actual_release_matches=int(interval_mask(tp, rp, "nhanes", outcome).sum()),
        actual_release_records=len(release),
    )
    if r == 2:
        ix = anchor["w1_sampling"][0]["indices"]
        aa, bb, zz = [x[j] for x, j in zip([train, test, q], ix)]
        for actual, truth in zip(w[0], [aa, bb]):
            cost = cdist(truth, zz) if z_only else cost_matrix(truth, zz, "nhanes")
            ii, jj = linear_sum_assignment(cost)
            np.testing.assert_allclose(cost[ii, jj].mean(), actual, rtol=1e-11, atol=1e-12)
    return result


def cpu(case, family, u, mode):
    root = candidate_folder(case, family, u, mode)
    out = root / "diagnostics.json"
    if out.exists():
        return
    train, test, other = arrays(*case)
    q = np.load(root / "screening.npz")["matrix"]
    anchor = read(REFERENCE / "diagnostics/joint_ddpm" / f"{case_key(*case)}.json")
    result = diagnostics(case, train, test, other, q, q, anchor)
    for name in ["actual_release_matches", "actual_release_records"]:
        result.pop(name)
    fit = read(root / "fit.json")
    native = fit["native"]
    gap = 100 * (native["test_mse"] / native["train_mse"] - 1)
    result.update(
        native=native,
        native_gap_percent=gap,
        passes=(
            gap <= 5
            and result["w1_gap_percent"] <= 20
            and result["ct"] >= result["ct_control_lower5"]
            and result["tolerance_matches"] / result["generated_records"]
            <= result["heldout_matches"] / result["heldout_records"]
        ),
    )
    write(out, result)


def summarize_candidates():
    rows = []
    for g in [1, 2]:
        for n in [500, 2000, 8000]:
            for family in families(n):
                for u in checkpoints(n):
                    for mode in modes(n):
                        paths = [candidate_folder((g, n, r), family, u, mode) for r in [0, 1]]
                        fits = [read(p / "fit.json") for p in paths]
                        diags = [read(p / "diagnostics.json") for p in paths]
                        row = dict(
                            outcome=OUTCOMES[g],
                            g=g,
                            n=n,
                            family=family,
                            updates=u,
                            variance=mode,
                            passes_both=all(x["passes"] for x in diags),
                            energy=float(np.mean([x["energy"] for x in fits])),
                            covariance_error=float(
                                np.mean([x["covariance_error"] for x in fits])
                            ),
                            raw_coefficient_MSE=float(
                                np.mean([x["raw_coefficient_MSE"] for x in fits])
                            ),
                            CT_flags=sum(x["ct"] < x["ct_control_lower5"] for x in diags),
                            MSE_gap_flags=sum(x["native_gap_percent"] > 5 for x in diags),
                            W1_gap_flags=sum(x["w1_gap_percent"] > 20 for x in diags),
                            match_flags=sum(
                                x["tolerance_matches"] / x["generated_records"]
                                > x["heldout_matches"] / x["heldout_records"]
                                for x in diags
                            ),
                        )
                        rows.append(row)
    write(BALANCE / "screening_summary.json", rows)
    write_csv(BALANCE / "screening_summary.csv", rows)
    chosen = []
    for g in [1, 2]:
        for n in [500, 2000, 8000]:
            group = [x for x in rows if x["g"] == g and x["n"] == n and x["passes_both"]]
            if not group:
                chosen.append(dict(g=g, n=n, no_passing_candidate=True))
                continue
            best = min(x["energy"] for x in group)
            near = [x for x in group if x["energy"] <= best + 0.05 * abs(best)]
            # Preserve two different quality checks for review rather than selecting on coefficient targets.
            first = min(near, key=lambda x: x["covariance_error"])
            second = min(group, key=lambda x: x["energy"])
            chosen.append(
                dict(
                    g=g,
                    n=n,
                    covariance_choice=first,
                    energy_choice=second,
                    passing_candidates=len(group),
                )
            )
    write(BALANCE / "shortlist.json", chosen)
    for row in chosen:
        print(row, flush=True)


def check_candidates(case):
    g, n, r = case
    settings = read(CHOICES / "selections_frozen.json")["conditional"][
        f"g{g}_n{n}_boosted_residual"
    ]
    for family in families(n):
        for u in checkpoints(n):
            for variance in modes(n):
                cpu(case, family, u, variance)
                if VERIFY:
                    folder = candidate_folder(case, family, u, variance)
                    suffix = f"candidates/{case_key(*case)}/{folder.name}/fit.json"
                    ref = archived("pilot", "conditional_nhanes_balance", suffix)
                    fit = read(folder / "fit.json")
                    for field in ("energy", "covariance_error", "raw_coefficient_MSE"):
                        np.testing.assert_allclose(
                            fit[field], ref[field], rtol=1e-8, atol=1e-10
                        )
                    ref = archived(
                        "pilot",
                        "conditional_nhanes_balance",
                        suffix.replace("fit.json", "diagnostics.json"),
                    )
                    assert read(folder / "diagnostics.json")["passes"] == ref["passes"]
    if n == 500:
        u = settings["updates"]
        source = candidate_folder(case, "white", u, "small")
        variant = RESIDUALS / "variants/whitened_selected" / case_key(*case)
        variant.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / "model.npz", variant / "model.npz")
        write(variant / "native.json", read(source / "fit.json")["native"])
        write(variant / "generated.json", dict(updates=u))


def zfit(r):
    initialize()
    root = MARGINAL / "Z" / f"r{r}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "complete.json").exists():
        return
    train, test, other = [x[:, 3:] for x in arrays(1, 500, r)]
    selected = read(CHOICES / "selections_frozen.json")["z"]["choices"]["d1_n500"]
    config = selected["config"]
    groups = read(CHOICES / "protocol.json")["categorical_z_groups"]

    def callback(u, model):
        folder = root / f"u{u}"
        folder.mkdir(exist_ok=True)
        model.save(folder / "model.npz")
        if u == 4000:
            with np.load(CHOICES / "Z" / zkey(500, r) / "model.npz") as old:
                for name, v in model.net.state_dict().items():
                    np.testing.assert_array_equal(v.cpu().numpy(), old[name])
        native = save_loss(
            folder / "losses.npz",
            model,
            train,
            np.vstack((test, other)),
            None,
            None,
            seed(13, 1, 500, r),
        )
        for g in [1, 2]:
            spec = read(CHOICES / "analysis_manifest.json")[case_key(g, 500, r)]
            q = model.generate(None, spec["diagnostic_z_seed"], size=20000)
            release = model.generate(None, spec["release_z_seed"], size=10000)
            legal_z(q, groups)
            legal_z(release, groups)
            np.savez_compressed(folder / f"g{g}.npz", diagnostic=q, release=release)
        write(folder / "native.json", native)

    fit_diffusion(train, None, config, seed(12, 1, 500, r), UPDATES, callback, groups)
    write(root / "complete.json", dict(complete=True))


def means(case):
    k = case_key(*case)
    models = joblib.load(CHOICES / "means" / k / "means.joblib")
    predict = lambda z: np.column_stack([m.predict(z) for m in models])
    for u in UPDATES:
        root = MARGINAL / k / f"z{u}"
        root.mkdir(parents=True, exist_ok=True)
        if (root / "inputs.npz").exists():
            continue
        z = np.load(MARGINAL / "Z" / f"r{case[2]}" / f"u{u}" / f"g{case[0]}.npz")
        np.savez_compressed(
            root / "inputs.npz",
            diagnostic_z=z["diagnostic"],
            release_z=z["release"],
            diagnostic_mean=predict(z["diagnostic"]),
            release_mean=predict(z["release"]),
        )


def responses(case):
    initialize()
    k = case_key(*case)
    model = Diffusion.load(RESIDUALS / "variants/whitened_selected" / k / "model.npz", "cuda")
    a = np.load(RESIDUALS / "inputs" / f"{k}.npz")
    loc, factor = a["residual_location"], a["residual_factor"]
    spec = read(CHOICES / "analysis_manifest.json")[k]
    for u in UPDATES:
        root = MARGINAL / k / f"z{u}"
        x = np.load(root / "inputs.npz")
        for mode in ["small", "large"]:
            target = root / mode
            target.mkdir(exist_ok=True)
            if (target / "generated.json").exists():
                continue
            data = {
                name: np.column_stack(
                    (
                        generate(model, x[name + "_z"], spec[name + "_xy_seed"], mode)
                        @ factor.T
                        + loc
                        + x[name + "_mean"],
                        x[name + "_z"],
                    )
                )
                for name in ["diagnostic", "release"]
            }
            np.savez_compressed(target / "draws.npz", **data)
            write(target / "generated.json", dict(complete=True))


def evaluate(case, u, mode):
    k = case_key(*case)
    root = MARGINAL / k / f"z{u}" / mode
    out = root / "analysis.json"
    if out.exists():
        return
    data = np.load(root / "draws.npz")
    q, release = data["diagnostic"], data["release"]
    train, test, other = arrays(*case)
    spec = read(CHOICES / "analysis_manifest.json")[k]
    params = config_for("fit_settings")["groups"][f"g{case[0]}_n{case[1]}"]["nuisance"]
    pred = oof_means(release, params, spec["analysis_seed"])[0]
    beta, gram = coefficient(release, None, spec["analysis_seed"], pred)
    anchor = read(REFERENCE / "diagnostics/joint_ddpm" / f"{k}.json")
    rd = diagnostics(case, train, test, other, q, release, anchor)
    zd = diagnostics(
        case, train[:, 3:], test[:, 3:], other[:, 3:], q[:, 3:], release[:, 3:], anchor, True
    )
    rn = read(RESIDUALS / "variants/whitened_selected" / k / "native.json")
    zn = read(MARGINAL / "Z" / f"r{case[2]}" / f"u{u}" / "native.json")
    flags = {}
    for name, d, native in [("response", rd, rn), ("Z", zd, zn)]:
        gap = 100 * (native["test_mse"] / native["train_mse"] - 1)
        d["native"] = native
        d["native_gap_percent"] = gap
        flags[name] = (
            gap <= 5
            and d["w1_gap_percent"] <= 20
            and d["ct"] >= d["ct_control_lower5"]
            and d["tolerance_matches"] / d["generated_records"]
            <= d["heldout_matches"] / d["heldout_records"]
        )
    write(
        out,
        dict(
            case=case,
            Z_updates=u,
            response_updates=read(
                RESIDUALS / "variants/whitened_selected" / k / "generated.json"
            )["updates"],
            variance=mode,
            estimate=beta.tolist(),
            MSE=float(np.mean((beta - np.array(spec["target_beta"])) ** 2)),
            response_diagnostics=rd,
            Z_diagnostics=zd,
            passes_both_components=all(flags.values()),
            component_passes=flags,
            gram=gram,
        ),
    )


def summarize_marginal():
    rows = []
    for g in [1, 2]:
        for u in UPDATES:
            for mode in ["small", "large"]:
                rr = [
                    read(MARGINAL / case_key(g, 500, r) / f"z{u}" / mode / "analysis.json")
                    for r in [0, 1]
                ]
                rows.append(
                    dict(
                        outcome=OUTCOMES[g],
                        g=g,
                        n=500,
                        Z_updates=u,
                        response_updates=rr[0]["response_updates"],
                        variance=mode,
                        MSE=float(np.mean([x["MSE"] for x in rr])),
                        passes_both_replicates=all(x["passes_both_components"] for x in rr),
                        response_CT_flags=sum(
                            x["response_diagnostics"]["ct"]
                            < x["response_diagnostics"]["ct_control_lower5"]
                            for x in rr
                        ),
                        Z_CT_flags=sum(
                            x["Z_diagnostics"]["ct"] < x["Z_diagnostics"]["ct_control_lower5"]
                            for x in rr
                        ),
                    )
                )
    write(MARGINAL / "summary.json", rows)
    write_csv(MARGINAL / "summary.csv", rows)
    for row in rows:
        print(row, flush=True)


def run_all():
    prepare()
    for n in (500, 2000, 8000):
        for r in (0, 1):
            gpu("marginal", n, r)
            for g in (1, 2):
                case = (g, n, r)
                response_inputs(*case)
                gpu("responses", *case)
                check_candidates(case)
    summarize_candidates()
    for r in (0, 1):
        gpu("compare-z", r)
        for g in (1, 2):
            case = (g, 500, r)
            means(case)
            gpu("compare-responses", *case)
            for u in UPDATES:
                for mode in ("small", "large"):
                    evaluate(case, u, mode)
    summarize_marginal()
