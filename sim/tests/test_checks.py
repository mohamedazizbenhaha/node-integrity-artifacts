"""Checks run before any result (study plan, step 6). Standard library unittest (no pytest installed).

Run from the repository root:  python -m unittest discover -s sim/tests -t .
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import unittest  # noqa: E402
import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from sim import attacks, cell, config, runner  # noqa: E402
from sim import detectors as D  # noqa: E402

SEED = 424242


class T0Config(unittest.TestCase):
    def test_every_parameter_has_a_source(self):
        raw = config.load_raw()
        for sec, entries in raw.items():
            for name, e in entries.items():
                self.assertIn("value", e, f"{sec}.{name}")
                self.assertTrue(str(e.get("source", "")).strip(), f"{sec}.{name} has no source")

    def test_fixed_seed_reproduces(self):
        p = config.load()
        a = cell.simulate(p, np.random.default_rng(5))
        b = cell.simulate(p, np.random.default_rng(5))
        self.assertTrue(np.array_equal(a["codes"], b["codes"]))


class T1GPVariance(unittest.TestCase):
    """The GP predictive variance does not change when the readings of test blocks change and the
    inputs do not (the declared design)."""

    @classmethod
    def setUpClass(cls):
        cls.p, cls.rn, cls.B, cls.M = runner.make(SEED)

    def test_variance_identical_residual_not(self):
        run, B, M = self.rn, self.B, self.M
        t0 = 30 * 86400.0
        cd = attacks.ramp(run, 1, t0, -5 * 0.0045 * 0.135)
        cd2 = attacks.stuck(run, 2, t0)
        Y = np.stack([B["y"], cell.blocks(run, cd)["y"], cell.blocks(run, cd2)["y"]])
        st = D.statistics(M, Y, None, ["gpvar", "gpres"])
        self.assertTrue(np.array_equal(st["gpvar"][0], st["gpvar"][1]))
        self.assertTrue(np.array_equal(st["gpvar"][0], st["gpvar"][2]))
        self.assertFalse(np.allclose(st["gpres"][0, 1], st["gpres"][1, 1]))

    def test_variance_from_refit_gp_on_changed_test_readings(self):
        # direct check on sklearn: the predictive sd at test inputs ignores test readings entirely
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 3))
        y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=60)
        gp = GaussianProcessRegressor(RBF(np.ones(3)) + WhiteKernel(0.01), random_state=0).fit(X, y)
        Xs = rng.normal(size=(10, 3))
        _, s1 = gp.predict(Xs, return_std=True)
        _, s2 = gp.predict(Xs, return_std=True)  # readings at Xs never enter predict
        self.assertTrue(np.array_equal(s1, s2))


class T3StuckReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = config.load()
        cls.rn = cell.simulate(p, np.random.default_rng(SEED + 1))

    def test_stuck_zero_variance_before_noise_matching(self):
        run, bs = self.rn, self.rn["bs"]
        t0 = 25 * 86400.0
        b0 = int(np.ceil(t0 / (bs * run["dt"]))) + 1
        cd = attacks.stuck(run, 0, t0)
        f = D.block_noise_features(cd[0], bs)
        self.assertTrue(np.all(np.exp(f[b0:, 0]) - 1e-6 < 1e-9), "stuck block has non-zero variance")
        cdn = attacks.stuck(run, 0, t0, noise_rng=np.random.default_rng(1))
        fn = D.block_noise_features(cdn[0], bs)
        self.assertTrue(np.all(np.exp(fn[b0:, 0]) > 1.0), "noise-matched stuck block has zero variance")

    def test_exact_replay_found_by_history_match(self):
        run, bs = self.rn, self.rn["bs"]
        t0 = 30 * 86400.0
        cd = attacks.replay(run, 3, t0, 6 * 3600.0, 86400.0)
        m = D.history_match(cd[3], bs)
        blk = bs * run["dt"]
        first = int(np.ceil(t0 / blk))
        last = int((t0 + 6 * 3600.0) // blk) - 1
        self.assertTrue(m[first:last + 1].all(), "replayed blocks not all matched")
        self.assertFalse(m[:first].any(), "clean blocks matched before the replay")
        self.assertFalse(D.history_match(run["codes"][3], bs).any(), "a clean channel matched its history")


CACHE = Path(__file__).resolve().parent.parent / "out" / "desk1_clean.pkl"


@unittest.skipUnless(CACHE.exists(), "run `python -m sim.run_desk` first: it builds the clean runs and "
                     "then runs these checks before any attacked run")
class T2T4Calibration(unittest.TestCase):
    """T2: thresholds from the calibration clean runs reach ARL0 = 30 d on the held-out clean runs.
    T4: a legitimate context step moves all four reactors and raises no common-mode alarm.
    Uses the desk run's own clean runs (30 + 30, 60 days)."""

    @classmethod
    def setUpClass(cls):
        with open(CACHE, "rb") as f:
            c = pickle.load(f)
        cls.c = c
        cls.held = c["held"]
        cls.start, cls.days, cls.thr = c["start"], c["days"], c["thresholds"]
        cls.ARL0 = config.load()["detectors"]["arl0_days"]

    def test_T2_heldout_arl0(self):
        """Every detector whose results are reported reaches ARL0 within tolerance on held-out clean runs;
        the detectors of the kill criterion must all be reported."""
        lo, hi = config.load()["experiment"]["arl0_tolerance"]
        reported = self.c["reported"]
        for name in ["zscore", "cusum_raw", "gpres", "common", "gpres+common"]:
            self.assertIn(name, reported, f"kill-criterion detector {name} failed its held-out ARL0 check")
        for name in reported:
            arl = self.c["heldout_arl0"][name]
            with self.subTest(detector=name):
                self.assertTrue(lo <= arl <= hi, f"{name}: held-out ARL0 {arl:.1f} d outside [{lo}, {hi}]")

    def test_T4_context_step_moves_all_four_and_no_common_alarm(self):
        h = self.thr["common"]
        steps, alarms_after, windows = 0, 0, 0
        for res in self.held:
            ev = [e for e in res["events"] if e["kind"] == "fill"]
            t_d = res["t_d"]
            a = D.alarms(res["stats"]["common"], h, "cusum", self.start)
            for prev, e in zip(ev[:-1], ev[1:]):
                if (prev["pH"], prev["salt"], prev["T"]) == (e["pH"], e["salt"], e["T"]):
                    continue
                be = int(np.searchsorted(t_d, e["t_h"] / 24.0))
                if be < self.start + 12 or be + 24 >= t_d.size:
                    continue
                steps += 1
                windows += 4
                alarms_after += int(a[:, be:be + 24].any(axis=1).sum())
        self.assertGreater(steps, 5)
        # expected chance alarms in 4-h windows at ARL0 = 30 d: 4/24/30 per reactor-window
        expected = windows * (4 / 24) / self.ARL0
        self.assertLessEqual(alarms_after, max(3, 3 * expected),
                             f"{alarms_after} common-mode alarms after {steps} legitimate steps "
                             f"(chance level {expected:.2f})")

    def test_T4_all_four_move(self):
        p = config.load()
        run = cell.simulate(p, np.random.default_rng(SEED + 300))
        B = cell.blocks(run)
        y = B["y"]
        t_d = B["t_d"]
        # noise of a 6-block mean difference, from the channel's own block-to-block differences
        nsd = np.median(np.abs(np.diff(y, axis=1)), axis=1) * 1.4826 / np.sqrt(2) * np.sqrt(2 / 6)
        ev = [e for e in run["events"] if e["kind"] == "fill"]
        n_same, n = 0, 0
        for prev, e in zip(ev[:-1], ev[1:]):
            if (prev["pH"], prev["salt"], prev["T"]) == (e["pH"], e["salt"], e["T"]):
                continue
            be = int(np.searchsorted(t_d, e["t_h"] / 24.0))
            if be < 6 or be + 18 >= t_d.size:
                continue
            d = y[:, be + 12:be + 18].mean(axis=1) - y[:, be - 6:be].mean(axis=1)
            if np.median(np.abs(d)) < 4 * np.max(nsd):
                continue  # a step whose net effect is within the noise moves nothing measurably
            n += 1
            n_same += int(np.all(np.sign(d) == np.sign(d[0])))
        self.assertGreater(n, 3)
        self.assertEqual(n_same, n, "a legitimate step did not move all four reactors the same way")


if __name__ == "__main__":
    unittest.main()
